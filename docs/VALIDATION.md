# Validation protocol — M3 frozen framework (no model results yet)

## 1. Official metric oracle and contracts

- Authoritative implementation: pinned `lifelines==0.30.3` (resolved with compatible `pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`, Python 3.13.7). Official within-stratum evaluation:
  `lifelines.utils.concordance_index(event_times=PROGRESSDAY, predicted_scores=-prediction, event_observed=PROGRESS)`. Higher prediction means higher progression risk / earlier progression.
- Combined competition score = `0.5 * trial_c_index + 0.5 * registry_c_index`; studies are never pooled. Local registry CV or stressed registry CV is never reported as the official combined score. Trial outcome validation is unavailable locally.
- Interfaces in `src/novartis_pfs/validation/metric.py`:
  - `domain_stratified_competition_score` — official combined score; requires both study strata and positive comparable pairs in each, otherwise raises `DomainStratificationError` explicitly.
  - `registry_concordance_index` / `fold_registry_concordance` — registry-only local scoring (landmark times >99 required).
  - `within_study_concordance` / `lifelines_concordance_index` — within-stratum scoring and direct lifelines wrapper.
  - `pairwise_diagnostics` / `comparable_pair_count` — independent O(n²) pairwise Harrell oracle and diagnostics.
  - `align_predictions_by_id` — exact string-ID alignment; duplicate/missing/extra IDs raise explicit count-only errors with no ID disclosure.
- `aggregation.py`: `summarize_repeated_cv` / `repeat_level_registry_summary` (repeat-level and fold-level summaries, pair-count-weighted within-fold sensitivity, fold SD/range, no global pooled OOF C-index) and `paired_fold_deltas` (paired candidate minus champion on matched folds).
- Verified conventions: event/event tied times excluded; equal-time event/censor comparable with censor treated as longer survivor; censor-before-event and two censored observations not comparable; tied predictions contribute 0.5; constant prediction gives 0.5 when comparable pairs exist; equal 50/50 domain weighting despite unequal population sizes; row-order and within-study strictly increasing transformations invariant; invalid event indicators, non-finite values and boolean predictions rejected; missing strata/no-pair strata fail combined scoring explicitly.
- Verification evidence (`reports/m3_metric_verification.json`): 21/21 deterministic cases passed; 200/200 randomized within-study differential trials and 80 domain-stratified trials (64 evaluated, 16 missing/no-pair explicitly rejected) had max |Δ|=0.0 against lifelines at tolerance `1e-12`.

## 2. Frozen confirmation partition (seed 2030)

- **Confirmation set**: 172 patients; **development set**: 974 patients (actual confirmation fraction 15.0087%, target 172), allocated deterministically and proportionally by event status × five observed-time strata using largest-remainder allocation with SHA-256 rank selection; no fallback needed. Event counts: confirmation 91 events / 81 censored; development 515 events / 459 censored. Ten cell allocations range from 5/33 to 37/248 confirmation/total; details in `reports/m3_confirmation_partition_summary.json`.
- Confirmation fingerprint: `d91d2c9d56883419ff0a9f81347608498a57df15bb07ec946a118b62ed40dc5e` (SHA-256; patient-level membership is not committed and is recomputed locally from raw `train.csv` + `configs/m3_validation.json`).
- The confirmation set is excluded from all development model fitting, hyperparameter/feature selection, preprocessing parameter estimation, ensemble-weight estimation and routine model comparison. **No confirmation performance was measured in M3.**
- A later Architect-authorized confirmation campaign must evaluate a locked candidate using a model trained without confirmation patients. After confirmation is accessed for performance evaluation, do not repeatedly tune against it or describe it as untouched. Final production refitting on all 1,146 labeled subjects is separate and must explicitly record the resulting limitation on independence of confirmation evidence.

## 3. Frozen repeated nested cross-validation (development partition only)

- Five patient-level outer folds × three predetermined repeat seeds `[2027, 2028, 2029]`; three inner folds per outer-training partition. Inner seeds: `int.from_bytes(sha256(f"{repeat_seed}:inner:{outer_fold_index}").digest()[:4], "big")`.
- Stratification: event status × five observed-time strata with exact gap-free boundaries `(99, 365]`, `(365, 730]`, `(730, 1095]`, `(1095, 1460]`, `(1460, ∞)` days; non-integer times supported. If a nonempty time-stratum cell has count below fold count, explicitly fall back to event-status-only stratification and record the reason; actual data required no fallback (all outer/inner fallbacks false).
- Deterministic assignment: within each stratum, patients are ranked by SHA-256 digest of seed/template/USUBJID and assigned round-robin to folds; independent of raw row ordering. Frozen split manifest: `reports/m3_fold_manifest.json`; fold balance: `reports/m3_fold_balance.csv`.
- Verified invariants: zero train/validation overlap; no confirmation patient in any development fold; every development patient appears exactly once as outer validation per repeat; inner validation folds partition each outer-training partition exclusively; inner folds are disjoint from outer validation and confirmation; every outer and inner validation fold has positive comparable pairs; all statuses are patient-level and linked longitudinal records follow the originating patient; deterministic row-order-invariant regeneration.
- Actual balance: outer validation n=192–200, events=101–106, censored=91–94, comparable pairs=11,768–12,931, min cell=5–6; inner validation n=256–265, events=135–140, comparable pairs=20,935–22,665, min cell=7–8.
- Repeat fingerprints: 2027 `da8be7afc47b49ed0d0d3fd53e553bd17ba85cd2afadaa3355f78a95be3fe355`; 2028 `2bd9243731b74d5c49e4bfc69c6167515075adc9da5d6614abc9aeccbbe8f4be`; 2029 `08aa667153b9ea60f92a177015520d2f5e60ac42c65c461866eef1124222f073`. All 15 outer-fold and 45 inner-fold fingerprints plus 19 raw-file SHA-256 fingerprints are in `reports/m3_fold_manifest.json`; patient-level membership stays local and is not committed.

## 4. Evaluation and reporting methodology

- **Primary local selection metric**: mean over repeats of each repeat's mean outer validation fold registry C-index. Report all 15 outer-fold C-indices, per-repeat means, fold sample SD (ddof=1), fold min/max/range, comparable pairs per fold, and pair-count-weighted within-fold C-index as a sensitivity summary. Never compute a naive global OOF C-index by pooling raw predictions from independently fitted fold models with potentially incompatible risk scales; any later fold-aware normalization must be documented.
- Paired candidate-versus-champion comparisons use matched `(repeat_seed, outer_fold)` records via `paired_fold_deltas`; report per-repeat mean deltas, overall repeat-averaged paired delta and paired delta SD. No empirical improvement margins or robustness tolerances are set in M3; M4 measures baseline variability first.
- Repeated folds overlap and are not independent; do not treat 15 fold scores as 15 independent observations. Predeclared paired patient-level bootstrap protocol for later robustness analyses (documented in `reports/m3_robustness_protocol.json`): resample patients with replacement stratified by event status × five time strata within development; all linked records/outcomes/fold memberships move with patient; candidate and champion use identical resampled patient multisets; recompute fold/repeat registry summary per replicate; B=2000, seed=3201; duplicates remain clustered by patient ID; degenerate no-comparable-pair replicates skipped and counted. Limitations: cannot remove repeated-fold dependence, model misspecification, domain shift or trial transportability gap; no confirmation access; no empirical thresholds.
- **Tuning/selection discipline**: hyperparameter selection, early stopping, feature selection, preprocessing fitting (imputation, scaling, clipping, rare-category handling, support filtering), representation learning and ensemble-weight estimation must happen strictly inside outer-training partitions using inner CV (or an explicitly documented nested split). Lock configuration before independent evaluation; outer results reused repeatedly for research are exploratory and must acknowledge selection optimism. Only a locked candidate goes to a later confirmation campaign.

## 5. Fold-isolation and leakage safeguards

- `src/novartis_pfs/validation/isolation.py` provides:
  - `assert_partition_integrity` / `assert_disjoint_ids` / `assert_records_follow_patients`.
  - `assert_no_forbidden_feature_columns` — rejects `USUBJID`, `STUDYTYPE`, `PROGRESS`, `PROGRESSDAY` as predictors.
  - `assert_no_outcome_columns` — forbids outcomes/routing metadata in patient-local feature aggregation inputs.
  - `FoldIsolationGuard` — validates fitting callables only receive rows from the allowed training partition and never protected validation/confirmation IDs; errors report counts only.
  - `FoldSafeTransformer` — fresh instance per fold; fits only on training rows; feature-only inputs; transform never receives IDs/targets; deep-copies fitted state so transform cannot mutate fitted parameters.
- Automated tests cover adversarial leakage attempts across imputation, scaling, clipping thresholds, rare-category handling, feature-support filtering, supervised feature selection, model tuning, early stopping, representation learning and ensemble-weight optimization.
- Deterministic patient-local aggregations independent of outcomes and other patients may be computed before splitting only with explicit documented semantics and feature-manifest provenance; the M2 audit is descriptive evidence, not a pre-fitted selector.
- Existing technical columns (IDs, hashes, row index, split membership, file path, STUDYTYPE) are never predictors.

## 6. Refined feature spaces and cross-domain robustness protocol

- M2 registry is preserved unchanged at `reports/m2_feature_space_manifest.json`; M3 refinement in `reports/m3_feature_space_refinement.json`:
  - `F_SHARED_CORE`: 57 candidate features; explicit acquisition-frequency and record-presence proxies excluded by default.
  - `F_SHARED_EXTENDED`: 274 entries = core + additional shared clinical variables + supported main-table acquisition-proxy columns and longitudinal acquisition definitions (all tagged as acquisition information).
  - `F_REGISTRY`: 26 preserved registry-only candidates (including documented trial-absent QRSINTERV/PRINTERV and sparse/acquisition-sensitive fields).
  - `F_HARMONIZED`: 8 preserved clinically documented deterministic transformations.
  - All spaces are candidate specifications only, not fitted feature matrices; no masked-code mappings inferred and no empirical trial invariance claimed.
- Predeclared outcome-independent robustness scenarios (not evaluated in M3; `reports/m3_robustness_protocol.json`):
  - **S01 Structural ECG incompatibility**: remove/mask QRSINTERV, PRINTERV and all dependent features; compare clean shared vs masked on identical folds.
  - **S02 Reduced longitudinal availability**: seeded (3101) deterministic observation thinning at 75% and 50% retention for VS/ECG/ECOG/QS1/QS2 using canonical row-order-invariant hash ranking; outcomes and Day-99 boundary untouched.
  - **S03 Acquisition-proxy sensitivity**: compare configurations with vs without supported main-table acquisition-proxy columns and longitudinal frequency/presence/missingness indicators.
  - **S04 Unsupported/unseen categories**: exclude all 60 zero-support columns; treat unobserved documented categories as unseen/missing without mapping inference; preserve unknown/NA codes distinctly.
  - **S05 Modality dropout**: predeclared ECG absent, QoL absent, ECG+QoL absent, all longitudinal absent, prior-history absent scenarios; outcomes/folds unchanged; no cross-modality imputation.
  - **S06 Clinical subgroup robustness**: predeclared feasible age, menopausal, initial stage, prior-record availability and baseline ECOG subgroups with support counts and predeclared adequacy floors (n≥100, events≥30, censored≥30, positive comparable pairs). 18 eligible, 4 descriptive-only excluded from quantitative promotion criteria (menopausal_missing, initial_stage_missing, baseline_stage_below_IV_sparse, metastatic_no_sparse). Evaluate within-fold subgroup C-index only when comparable pairs >0; never pool raw risk predictions across folds.
- Rules: all scenarios reproducible, outcome-independent, use identical frozen folds, preserve outcomes and Day-99 boundary; no scenario parameter estimated from outcomes or from the six synthetic test placeholders; clean registry CV, stressed registry CV and unavailable trial performance are reported separately; stress scenarios are registry robustness proxies, never measured clinical-trial C-indices or causal claims.

## Submission gate

Local release candidate must pass tests, generate finite risks for all dynamic test IDs and meet documented comparison/robustness criteria. No notebook unless owner authorizes. When authorized, verify offline Kaggle equivalence and runtime separately. No model, notebook or submission exists in M3.

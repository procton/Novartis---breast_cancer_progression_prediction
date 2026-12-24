# M9.2 — Variance-Reduced Survival Ensemble Research

**Status:** COMPLETE locally — awaiting Architect review and Owner authorization.  
**Starting checkpoint:** `fbc9067ff7bfcdbfc6b7605f732bd1aa04b85b88`  
**Configuration:** `configs/m9_2_variance_reduction.json` SHA-256 `844c92ae7aabe599899f6a97e6dedd5979c8eea4eda36593bf4453a5068212dd`  
**Date:** 2026-12-24  
**Deployment effect:** none — K03 (`ENS_K02_XGBCOX_RANK`) remains immutable reference deployment champion; no M9.1 threshold revision, no automatic M9.1 promotion, no Kaggle notebook, GPU execution, submission, deployment promotion, M9.3 or confirmation-partition access.

## 1. Scope and compliance

- Evaluated only the frozen 974-patient development partition; 172-patient confirmation partition untouched.
- Verified 26 protected artifact hashes and 19 raw CSV files unchanged.
- Fixed panel, seed count 16, subsampling fraction 0.8, accepted model hyperparameters, fixed 10% T730 weight and fixed 100 boosting rounds were frozen before new candidate evaluation; no continuous weight search, stacking, subgroup weights, public-leaderboard optimization, additional seeds/fractions/hyperparameters or TabICL retraining.
- All patient-level predictions, fitted member states, sampling memberships and checkpoints remain exclusively in ignored `artifacts/m9_2/`; committed reports are aggregate-only.

## 2. Stage A — Reference verification

- K03 reconstructed from accepted M7 component checkpoints (`REF_K02_AFT_ECOG_CLEAN`, `M7_XGBCOX_ECOG_CLEAN`, `M7_RANK_TRANSFER_CLEAN`) with accepted per-component training-reference ECDFs and equal 1/3 average: clean `0.649927529242`, worst frozen `0.642222758886` at `S05d_longitudinal_absent`, mean frozen `0.647185483631` (expected `0.649927529242` / `0.642222758886` / `0.647185483631`).
- M9.1 W10 reconstructed from checksum-verified M9.1 normalized T730 artifacts and K03: clean `0.651638516494`, worst frozen `0.643065124583` at `S05d_longitudinal_absent`, mean frozen `0.648559823415` (expected `0.651638516494` / `0.643065125` / `0.648559823`).
- T730 normalized component: clean `0.642519950438`, worst frozen `0.637987544331`, mean frozen `0.640974255805`.
- Exact M9.1 report fold max diffs: K03 clean/scenario `0.000e+00` / `0.000e+00`; M9.1 W10 clean/scenario `0.000e+00` / `0.000e+00`; T730 clean/scenario `0.000e+00` / `0.000e+00` (tolerance `1e-12`).
- No TabICLv2 retraining: T730 reference normalization and stress caches were checksum-verified; aggregate max recomputed clean normalization diff `0.000e+00` and stress-cache clean diff `0.000e+00`, reference sizes `774–782`.

## 3. Stage B/C — Variance-reduced components and stability

- **A16:** 16 seeds 0–15, only `seed` changed; fixed 100 boosting rounds, no early stopping, full outer-training partition, accepted preprocessing/objective. Parity seed-0 vs accepted checkpoint overall max diff `0.000e+00` (tolerance `1.0e-12`).
  - Between-seed clean prediction variance (mean across patients/folds): raw `5236.74045384`, normalized `0.00251623`.
  - Within-fold pairwise Spearman rank correlation: raw mean `0.9659`, normalized mean `0.9659` (min normalized pairwise across folds `0.9268`).
  - Individual member clean C-index distribution across 15 folds ×16 members: mean `0.640313`, SD `0.022645`, min `0.591656`, median `0.640197`, max `0.690534`; aggregated component clean primary `0.642445574447`.
  - Convergence/numerical validity: `240/240` members valid; total warnings `0`; member fit wall sum `8.848 s`; peak-memory measurements in `reports/m9_2_runtime_resources.json`.
- **C16:** 16 seeds 0–15, only `seed` changed; fixed 100 boosting rounds, no early stopping, full outer-training partition, accepted preprocessing/objective. Parity seed-0 vs accepted checkpoint overall max diff `0.000e+00` (tolerance `1.0e-12`).
  - Between-seed clean prediction variance (mean across patients/folds): raw `0.00329077`, normalized `0.00090375`.
  - Within-fold pairwise Spearman rank correlation: raw mean `0.9872`, normalized mean `0.9872` (min normalized pairwise across folds `0.9676`).
  - Individual member clean C-index distribution across 15 folds ×16 members: mean `0.641532`, SD `0.017982`, min `0.611960`, median `0.639595`, max `0.674269`; aggregated component clean primary `0.642182401297`.
  - Convergence/numerical validity: `240/240` members valid; total warnings `0`; member fit wall sum `6.935 s`; peak-memory measurements in `reports/m9_2_runtime_resources.json`.
- **R16:** 16 deterministic stratified patient subsamples (seeds 0–15) at fraction 0.8 without replacement, accepted `F_SHARED_TRANSFER_V2` and ranking params l2=1.0/max_iter=400; preprocessing fit exclusively on each member subsample; comparable pairs from subsample targets only; no duplicates/fabricated outcomes/validation-outcome contamination.
  - Sampled patients per member: `619–626` (mean `623.800`), realized fraction mean `0.8006`; all strata represented on all members `True`; duplicates absent `True`; all pairs within member subsamples; member pair counts `123374–127276`.
  - Between-member clean prediction variance (mean across patients/folds): raw `0.00945497`, normalized `0.00541854`; mean pairwise rank Spearman raw `0.9274`, normalized `0.9274`.
  - Individual member clean C-index distribution: mean `0.625657`, SD `0.019316`, min `0.570291`, median `0.625878`, max `0.664458`; aggregated R16 clean primary `0.629354699608` vs matched full-training R0 `0.629902710470`.
  - R16 convergence `True`, encoder feature counts `144–151`, member fit wall sum `106.965 s`; R0 parity overall max diff `0.000e+00`.

### Component clean/frozen/schedule concordance context

| Component | Clean primary | Worst frozen | Mean frozen | Worst schedule | Mean schedule |
|---|---:|---:|---:|---:|---:|
| `A0` | 0.642880 | 0.638215 (K01_S_ECOG_BASELINE_ONLY) | 0.641183 | 0.639907 (SCHED_EARLY_FOLLOWUP_RETAINED) | 0.641193 |
| `C0` | 0.641142 | 0.635817 (K01_S_ECOG_BASELINE_ONLY) | 0.639196 | 0.637866 (SCHED_EARLY_FOLLOWUP_RETAINED) | 0.639443 |
| `R0` | 0.629903 | 0.617118 (S05e_prior_history_absent) | 0.626563 | 0.626629 (SCHED_56D_CADENCE) | 0.628872 |
| `A16` | 0.642446 | 0.637473 (K01_S_ECOG_BASELINE_ONLY) | 0.640929 | 0.639326 (SCHED_EARLY_FOLLOWUP_RETAINED) | 0.640937 |
| `C16` | 0.642182 | 0.636327 (K01_S_ECOG_BASELINE_ONLY) | 0.640152 | 0.638567 (SCHED_EARLY_FOLLOWUP_RETAINED) | 0.640334 |
| `R16` | 0.629355 | 0.616472 (S05e_prior_history_absent) | 0.626435 | 0.626257 (SCHED_56D_CADENCE) | 0.628757 |
| `T730` | 0.642520 | 0.637988 (K01_S_ECOG_DROPOUT) | 0.640974 | 0.640071 (SCHED_LATE_FOLLOWUP_RETAINED) | 0.641306 |

## 4. Stage D — Locked panel

| Candidate | Formula | Role |
|---|---|---|
| `REF_K03` | (A0 + C0 + R0) / 3 | reference |
| `REF_M9_1_W10` | 0.90 * REF_K03 + 0.10 * T730 | reference |
| `M9_2_SEED16` | (A16 + C16 + R0) / 3 | candidate |
| `M9_2_RANK16` | (A0 + C0 + R16) / 3 | candidate |
| `M9_2_FULL16` | (A16 + C16 + R16) / 3 | candidate |
| `M9_2_SEED16_TABICL` | 0.90 * M9_2_SEED16 + 0.10 * T730 | candidate |
| `M9_2_FULL16_TABICL` | 0.90 * M9_2_FULL16 + 0.10 * T730 | candidate |

## 5. Stage E — Clean repeated CV, paired uncertainty and complementarity

| Candidate | Clean primary | Δ vs K03 | Fold W/L/T vs K03 | Bootstrap Δ vs K03 [95% CI] | Δ vs M9.1 W10 | Bootstrap Δ vs M9.1 W10 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.649928 | +0.000000 | 0/0/15 | reference | -0.001711 | reference |
| `REF_M9_1_W10` | 0.651639 | +0.001711 | 12/3/0 | +0.001696 [+0.000120, +0.003335] | +0.000000 | reference |
| `M9_2_SEED16` | 0.649282 | -0.000645 | 7/8/0 | -0.000641 [-0.002366, +0.001095] | -0.002356 | -0.002337 [-0.004603, -0.000202] |
| `M9_2_RANK16` | 0.650372 | +0.000445 | 6/8/1 | +0.000451 [-0.000435, +0.001329] | -0.001266 | -0.001244 [-0.002762, +0.000331] |
| `M9_2_FULL16` | 0.649446 | -0.000482 | 7/8/0 | -0.000482 [-0.002324, +0.001264] | -0.002192 | -0.002178 [-0.004442, -0.000110] |
| `M9_2_SEED16_TABICL` | 0.650341 | +0.000414 | 10/5/0 | +0.000436 [-0.001691, +0.002502] | -0.001297 | -0.001260 [-0.002892, +0.000292] |
| `M9_2_FULL16_TABICL` | 0.650216 | +0.000289 | 10/5/0 | +0.000300 [-0.002157, +0.002570] | -0.001422 | -0.001396 [-0.003079, +0.000315] |

Bootstrap B=2000, seed 3201, paired patient-level resampling with common weights across all panel/component models and repeats on fixed OOF predictions; frequencies are not posterior probabilities and intervals including zero do not establish statistical significance. Per-fold and repeat results: `reports/m9_2_cv_results.json`; full paired deltas: `reports/m9_2_paired_comparisons.json`.

### Matched effects and TabICL addition

| Matched comparison | Observed Δ | Bootstrap 95% CI | Category |
|---|---:|---:|---|
| `M9_2_SEED16_TABICL` − `M9_2_SEED16` | +0.001059 | [-0.000519, +0.002721] | tabicl_addition_after_variance_reduction |
| `M9_2_FULL16_TABICL` − `M9_2_FULL16` | +0.000770 | [-0.000899, +0.002460] | tabicl_addition_after_variance_reduction |
| `A16` − `A0` | -0.000434 | [-0.003719, +0.002788] | matched_component_effect |
| `C16` − `C0` | +0.001040 | [-0.001179, +0.003206] | matched_component_effect |
| `R16` − `R0` | -0.000548 | [-0.002234, +0.001131] | matched_component_effect |

### Complementarity relative to K03

| Candidate | Within-fold Spearman | Pair disagreement fraction | Recovered equiv. pairs† | Lost equiv. pairs† | Net equiv. pairs† |
|---|---:|---:|---:|---:|---:|
| `REF_K03` | 1.0000 | 0.0000 | 0.00 | 0.00 | 0.00 |
| `REF_M9_1_W10` | 0.9979 | 0.0162 | 1629.50 | 1319.00 | 310.50 |
| `M9_2_SEED16` | 0.9960 | 0.0232 | 2059.00 | 2177.00 | -118.00 |
| `M9_2_RANK16` | 0.9993 | 0.0087 | 830.00 | 749.00 | 81.00 |
| `M9_2_FULL16` | 0.9955 | 0.0252 | 2254.00 | 2342.00 | -88.00 |
| `M9_2_SEED16_TABICL` | 0.9944 | 0.0278 | 2577.50 | 2501.50 | 76.00 |
| `M9_2_FULL16_TABICL` | 0.9936 | 0.0298 | 2751.00 | 2698.00 | 53.00 |

†Descriptive totals across 15 overlapping fold evaluations, not independent. Pair score = 1 concordant, 0.5 tied, 0 discordant; recovered/lost = positive/negative pair-score difference; net = recovered − lost. Complementarity vs M9.1 W10 and matched components is in `reports/m9_2_complementarity.json`.

## 6. Stage F — Robustness, schedule and pseudo-domain evaluation

| Candidate | Worst frozen (scenario) | Δ worst frozen vs K03 | Mean frozen | Δ mean frozen vs K03 | Worst schedule | Δ worst schedule vs K03 | Mean schedule | Δ mean schedule vs K03 | Pseudo-domain mean | Δ pseudo vs K03 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.642223 (S05d_longitudinal_absent) | +0.000000 | 0.647185 | +0.000000 | 0.645895 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.000000 | 0.648129 | +0.000000 | 0.648555 | +0.000000 |
| `REF_M9_1_W10` | 0.643065 (S05d_longitudinal_absent) | +0.000842 | 0.648560 | +0.001374 | 0.647379 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.001484 | 0.649536 | +0.001406 | 0.650401 | +0.001847 |
| `M9_2_SEED16` | 0.641978 (S05d_longitudinal_absent) | -0.000245 | 0.646488 | -0.000697 | 0.645551 (SCHED_EARLY_FOLLOWUP_RETAINED) | -0.000343 | 0.647750 | -0.000379 | 0.647798 | -0.000756 |
| `M9_2_RANK16` | 0.642350 (S05d_longitudinal_absent) | +0.000127 | 0.647357 | +0.000171 | 0.645944 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.000049 | 0.648334 | +0.000204 | 0.649448 | +0.000893 |
| `M9_2_FULL16` | 0.641762 (S05d_longitudinal_absent) | -0.000461 | 0.646601 | -0.000585 | 0.645829 (SCHED_EARLY_FOLLOWUP_RETAINED) | -0.000066 | 0.647983 | -0.000146 | 0.648018 | -0.000536 |
| `M9_2_SEED16_TABICL` | 0.642873 (S05d_longitudinal_absent) | +0.000650 | 0.647615 | +0.000429 | 0.646552 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.000657 | 0.648638 | +0.000509 | 0.649420 | +0.000866 |
| `M9_2_FULL16_TABICL` | 0.642569 (S05d_longitudinal_absent) | +0.000346 | 0.647609 | +0.000423 | 0.646945 (SCHED_EARLY_FOLLOWUP_RETAINED) | +0.001050 | 0.648720 | +0.000591 | 0.649024 | +0.000469 |

- M9.1 reference stress reproduction on identical folds: frozen fold max diff `0.000e+00`, schedule fold max diff `0.000e+00` (tolerance `1e-12`).
- All stresses applied to validation features only; clean-fitted member states, preprocessing and training-derived ECDF references reused unchanged; no member was retrained per stress scenario. Stress metadata summary and between-member variance changes are reported in `reports/m9_2_robustness_results.json` and `reports/m9_2_schedule_robustness.json`.

### Frozen scenario primary concordance

| Scenario | `REF_K03` | `REF_M9_1_W10` | `M9_2_SEED16` | `M9_2_RANK16` | `M9_2_FULL16` | `M9_2_SEED16_TABICL` | `M9_2_FULL16_TABICL` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S01` | 0.649928 | 0.651639 | 0.649282 | 0.650372 | 0.649446 | 0.650341 | 0.650216 |
| `S02_75pct` | 0.643047 | 0.644889 | 0.642785 | 0.643637 | 0.642960 | 0.644206 | 0.644598 |
| `S02_50pct` | 0.644059 | 0.645963 | 0.643425 | 0.644507 | 0.643769 | 0.645177 | 0.645136 |
| `S04` | 0.649928 | 0.651639 | 0.649282 | 0.650372 | 0.649446 | 0.650341 | 0.650216 |
| `S05a_ecg_absent` | 0.648782 | 0.650084 | 0.647751 | 0.649040 | 0.648067 | 0.649191 | 0.649396 |
| `S05b_qol_absent` | 0.649363 | 0.650358 | 0.648775 | 0.649251 | 0.649048 | 0.649721 | 0.649680 |
| `S05c_ecg_and_qol_absent` | 0.648635 | 0.649831 | 0.647297 | 0.648777 | 0.647533 | 0.648742 | 0.649144 |
| `S05d_longitudinal_absent` | 0.642223 | 0.643065 | 0.641978 | 0.642350 | 0.641762 | 0.642873 | 0.642569 |
| `S05e_prior_history_absent` | 0.646891 | 0.648942 | 0.646606 | 0.646990 | 0.646580 | 0.648035 | 0.648350 |
| `S03_input_ablation` | 0.650311 | 0.651763 | 0.649564 | 0.650624 | 0.649599 | 0.650381 | 0.650468 |
| `K01_S_ECOG_DROPOUT` | 0.645877 | 0.646271 | 0.645247 | 0.645637 | 0.645426 | 0.645490 | 0.645440 |
| `K01_S_ECOG_BASELINE_ONLY` | 0.645710 | 0.646903 | 0.644850 | 0.645617 | 0.644741 | 0.646020 | 0.645541 |
| `K01_S_ECOG_FOLLOWUP_ONLY` | 0.648657 | 0.649932 | 0.647507 | 0.648463 | 0.647435 | 0.648475 | 0.648163 |

### Schedule scenario primary concordance

| Scenario | `REF_K03` | `REF_M9_1_W10` | `M9_2_SEED16` | `M9_2_RANK16` | `M9_2_FULL16` | `M9_2_SEED16_TABICL` | `M9_2_FULL16_TABICL` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `SCHED_28D_CADENCE` | 0.648766 | 0.650234 | 0.648154 | 0.649363 | 0.648416 | 0.648999 | 0.648755 |
| `SCHED_56D_CADENCE` | 0.647970 | 0.649516 | 0.647429 | 0.648249 | 0.647656 | 0.648634 | 0.648264 |
| `SCHED_EARLY_FOLLOWUP_RETAINED` | 0.645895 | 0.647379 | 0.645551 | 0.645944 | 0.645829 | 0.646552 | 0.646945 |
| `SCHED_LATE_FOLLOWUP_RETAINED` | 0.648159 | 0.649404 | 0.648122 | 0.648537 | 0.648271 | 0.648445 | 0.648625 |
| `SCHED_ONE_FOLLOWUP_PER_TABLE_MODALITY` | 0.648111 | 0.649610 | 0.647743 | 0.648290 | 0.648088 | 0.648737 | 0.648993 |
| `SCHED_MISSING_LATE_FOLLOWUP` | 0.648643 | 0.650251 | 0.648476 | 0.648702 | 0.648574 | 0.649378 | 0.649782 |
| `SCHED_COMPLETE_QOL_DROPOUT` | 0.649363 | 0.650358 | 0.648775 | 0.649251 | 0.649048 | 0.649721 | 0.649680 |

### Between-member variance changes under stress (normalized mean member variance, fold average)

| Component | Clean | Δ frozen scenarios min/max vs clean | Δ schedule scenarios min/max vs clean |
|---|---:|---:|---:|
| `A16` | 0.00251623 | -0.00007339 / +0.00000000 | -0.00004435 / +0.00000000 |
| `C16` | 0.00090375 | -0.00001452 / +0.00006433 | -0.00001523 / +0.00000000 |
| `R16` | 0.00541854 | -0.00224959 / +0.00000000 | -0.00068307 / -0.00001447 |

### Clinical pseudo-domain diagnostics

Clinical pseudo-domains are observable registry proxies (not clinical-trial populations); all eligible domains under the accepted M8C adequacy rule were evaluated descriptively and embedded in `reports/m9_2_robustness_results.json`.

## 7. Assessment, improvement over M9.1 W10, and decision

| Candidate | Clean Δ vs K03 | Worst frozen Δ | Mean frozen Δ | Mean schedule Δ | Pseudo Δ | Route A | Route B | Improves clean over M9.1 W10 | Recommended |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| `REF_K03` | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | False | False | -0.001711 (False) | False |
| `REF_M9_1_W10` | +0.001711 | +0.000842 | +0.001374 | +0.001406 | +0.001847 | False | False | +0.000000 (False) | False |
| `M9_2_SEED16` | -0.000645 | -0.000245 | -0.000697 | -0.000379 | -0.000756 | False | False | -0.002356 (False) | False |
| `M9_2_RANK16` | +0.000445 | +0.000127 | +0.000171 | +0.000204 | +0.000893 | False | False | -0.001266 (False) | False |
| `M9_2_FULL16` | -0.000482 | -0.000461 | -0.000585 | -0.000146 | -0.000536 | False | False | -0.002192 (False) | False |
| `M9_2_SEED16_TABICL` | +0.000414 | +0.000650 | +0.000429 | +0.000509 | +0.000866 | False | False | -0.001297 (False) | False |
| `M9_2_FULL16_TABICL` | +0.000289 | +0.000346 | +0.000423 | +0.000591 | +0.000469 | False | False | -0.001422 (False) | False |

- M9.1 Route A: clean Δ vs K03 ≥ +0.003 and worst/mean frozen stress degradation ≤ 0.002 (thresholds unchanged).
- M9.1 Route B: worst frozen Δ ≥ +0.005, mean frozen Δ ≥ 0.0, clean Δ ≥ −0.002, mean schedule Δ ≥ −0.002, mean eligible pseudo-domain Δ ≥ −0.003 (thresholds unchanged).
- Improvement over M9.1 W10 is reported as a descriptive clean/frozen/schedule/pseudo-domain comparison and bootstrap interval; it does not alter Route A/B thresholds or permit retrospective promotion of M9.1.
- **Decision:** `RETAIN_K03_NO_CANDIDATE_MEETS_PREDECLARED_ROUTE` — No locked M9_2_* candidate meets either predeclared M9.1 route; K03 remains immutable reference deployment champion and this is documented as a negative research result. No further seed/bagging search is authorized automatically.
- Only locked new `M9_2_*` candidates may be recommended; `REF_K03` and `REF_M9_1_W10` are context rows. Thresholds are engineering screening criteria, not statistical guarantees; development evidence only.

## 8. Runtime, tests, artifacts and limitations

- Member-level checkpoint persistence, verified fold/member artifact fingerprints, interrupted-run recovery, component reuse across all candidates, and configurable CPU fold parallelism (default 1, max 3 workers × 2 XGBoost threads = 6 training threads; 10 GiB process-tree target) are implemented in `src/novartis_pfs/m9_2/runner.py` and `scripts/run_m9_2_campaign.py`.
- Actual feasibility-fold, full-campaign, worker and peak-memory measurements are recorded in `reports/m9_2_runtime_resources.json`; one predeclared feasibility fold `(2027,0)` is executed before scaling the full campaign. No GPU execution occurred.
- Full regression suite results and focused M9.2 test counts are recorded in the milestone completion report; tests cover seed-0 reference parity, deterministic multi-seed aggregation, subsample reproducibility/isolation/pair correctness, fold-local preprocessing/normalization, validation-outcome isolation, clean-state reuse across stresses, patient/prediction alignment, checkpoint tamper rejection, exact candidate weights, confirmation protection and deterministic aggregate evidence.
- All patient-level predictions, fitted member artifacts and sampling memberships remain in ignored `artifacts/m9_2/`; committed reports contain aggregate results only.
- Registry development concordance is not the official combined trial/registry score and cannot establish clinical-trial performance.
- M9.2 results are exploratory development evidence on a development partition used in prior model-selection decisions; independent confirmation-partition evaluation was not performed.
- Between-member prediction variance and rank correlation describe model instability, not calibrated uncertainty or statistical significance.
- Cross-fitted training-only ECDF normalization and inherited KM pseudo-target/RMST assumptions remain as in accepted M8A/M9.1; no TabICLv2 retraining occurred.
- Frozen robustness and schedule stresses are registry proxy perturbations, not measured clinical-trial observation schedules; pseudo-domains are registry proxies, not trial populations.
- Repeated outer folds overlap; bootstrap resamples fixed OOF predictions without refitting/selection uncertainty.

## 9. Deliverables

- `configs/m9_2_variance_reduction.json`
- `reports/m9_2_component_stability.json`
- `reports/m9_2_cv_results.json`
- `reports/m9_2_paired_comparisons.json`
- `reports/m9_2_robustness_results.json`
- `reports/m9_2_schedule_robustness.json`
- `reports/m9_2_complementarity.json`
- `reports/m9_2_candidate_comparison.csv`
- `reports/m9_2_runtime_resources.json`
- `reports/M9_2_variance_reduced_survival_ensemble.md`

**Stop condition:** M9.2 complete locally; await Architect review and Owner authorization. No M9.3, confirmation access, K03 modification, deployment notebook or Kaggle submission performed.

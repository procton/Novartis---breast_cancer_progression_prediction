# M20 — Pair-stratified survival ranking and validation protocol revision

**Principal status:** `M20_NEGATIVE_SCREENING_RESULT`

**Starting checkpoint:** `edad4d52df1689be0277e5468cf3fb03cbb1eb48`

**Config SHA-256:** `bf5e8dfdad5ee267173945eeb4bb5015c8349021c2bd4cdcaa892015327573fc`

**Experiment fingerprint:** `c33f89e052f20bd150c5d6aabb2e155356020daff616e6989d133c1d61bc5c02`

**Deployment disposition:** K03/K04.1a remain unchanged; no automatic promotion, notebook or submission

## 1. Executive summary

- Reference reconstruction: **PASS**; K03 clean `0.649927529242`, repeat-2027 `0.656512461210`, worst frozen `0.642222758886` (`S05d_longitudinal_absent`), worst schedule `0.645894920163` (`SCHED_EARLY_FOLLOWUP_RETAINED`).
- Objective verification: **PASS** (23 synthetic checks plus real 15-fold R0/E0 parity recorded separately).
- Stage C pair audit: 15-fold total **183536** comparable-pair instances; event/event **78758**, event/censor **104778**; initial-stage unclassified **16756**.
- Panel: six standalone rankers and six corresponding equal-weight K03 ensembles evaluated on all 15 frozen outer folds.
- Mechanism promising (standalone): 0/5.
- Ensemble Route A/B passed: 0/5.
- Final principal status: **`M20_NEGATIVE_SCREENING_RESULT`**.

## 2. Scope, preservation and validation governance

- CPU-only; frozen 974-patient development partition; 15 frozen outer folds (three repeats × five folds); no confirmation/hidden-test access, full-1,146 diagnostic/refit, external data, GPU, new dependencies, notebook or submission.
- Accepted M3 partitions, K03/K04.1a artifacts, raw data and all M1–M19R historical detached evidence remain unchanged.
- `reports/m18_1_comparison_matrix_erratum.md` and `reports/m18_1_corrected_comparison_matrix.csv` version the M18 comparator-label correction without modifying historical files.
- Prospective validation governance revision (ADR-075) requires full 15-fold evaluation for bounded affordable panels; single-repeat screening remains only for separately justified expensive experiments; no historical branch reopened and no threshold modified retrospectively.
- Repeated development validation remains exploratory and cannot recover independent confirmation status.

## 3. Objective definitions

For exact comparable training pair sets from the accepted Harrell/M6 convention, with score `r_i = beta^T x_i`, each pair loss is `l_ij = log(1 + exp(-(r_i - r_j))) = logaddexp(0, r_j - r_i)`.

- `L_global = mean_{P} l_ij`.
- `L_short = mean_{P_short} l_ij`, where observed gap `d_ij = PROGRESSDAY_j - PROGRESSDAY_i <= 365`.
- `L_short_EE = mean_{P_short_EE} l_ij`, restricting to event/event pairs of observed gap `<=365`.
- `L_within = mean_{P_within} l_ij`, where both patients have supported initial stage and are both stage IV or both below IV; missing/unclassified remain in global only.

For an event/censor pair, the observed gap is a lower bound on latent progression-time separation and is never a known progression-time difference. No censored outcome is converted to an event.

Each locked objective is `L = sum_k w_k L_k + 0.5 * 1.0 * ||beta||^2`, with component weights summing to one and each conditional loss averaged over its own eligible pair set. External verification: convex weighted logistic objective, analytic gradient finite-difference error recorded, deterministic L-BFGS-B, identical L2=1.0 and max_iter=400 as accepted component C.

| Ranker | Global | Short observed | Short event/event | Within initial stage | Targeted strata |
|---|---:|---:|---:|---:|---|
| R0_UNIFORM | 1.00 | 0.00 | 0.00 | 0.00 | none (baseline) |
| R1_SHORT_OBSERVED | 0.75 | 0.25 | 0.00 | 0.00 | observed_gap_le_365 |
| R2_SHORT_EVENT_EVENT | 0.75 | 0.00 | 0.25 | 0.00 | short_event_event_le_365 |
| R3_WITHIN_STAGE | 0.75 | 0.00 | 0.00 | 0.25 | within_initial_stage_supported |
| R4_JOINT_OBSERVED | 0.50 | 0.25 | 0.00 | 0.25 | observed_gap_le_365, within_initial_stage_supported |
| R5_JOINT_EVENT_EVENT | 0.50 | 0.00 | 0.25 | 0.25 | short_event_event_le_365, within_initial_stage_supported |

## 4. Reference and pair-stratification evidence

### 4.1 K03 reference reconstruction

| Repeat / aggregate | C-index |
|---|---:|
| Clean primary | 0.649927529242 |
| Repeat 2027 | 0.656512461210 |
| Repeat 2028 | 0.650908663028 |
| Repeat 2029 | 0.642361463488 |
| Worst frozen (`S05d_longitudinal_absent`) | 0.642222758886 |
| Mean frozen | 0.647185483631 |
| Worst schedule (`SCHED_EARLY_FOLLOWUP_RETAINED`) | 0.645894920163 |
| Mean schedule | 0.648129485001 |

All checks passed: **True**. Accepted K03 reference component standalone primaries A/B/C (normalized component scores) are `0.642879686373` / `0.641142382092` / `0.629902710470`.

Note on standalone R0: M20 evaluates the standalone linear ranker on its raw risk score, giving R0 primary `0.629850836971`. This matches the historical M7 raw candidate-C primary, whereas the accepted reference component-C standalone primary `0.629902710470` is computed after the accepted step-ECDF normalization. R0 raw predictions, training reference and all-scenario normalized component-C predictions match accepted checkpoints with 0.0 differences; the E0 K03 ensemble is evaluated on the accepted normalized component and matches K03 exactly.

### 4.2 Pair reconstruction reconciliation

| Pair category | 15-fold pair instances | K03 aggregate pair-weighted concordance |
|---|---:|---:|
| all | 183536 | 0.650063202859 |
| event_event | 78758 | 0.605462302242 |
| event_censor | 104778 | 0.683588157819 |
| event_censor_equal_time | 70 | 0.600000000000 |
| gap_0_180 | 30062 | 0.559194331714 |
| gap_181_365 | 26627 | 0.597739136966 |
| gap_366_730 | 42535 | 0.633595862231 |
| gap_gt_730 | 84312 | 0.707295521397 |
| within_initial_stage_iv | 22228 | 0.599356667267 |
| within_initial_stage_below_iv | 67011 | 0.665868290281 |
| cross_initial_stage_supported | 77541 | 0.641602507061 |
| initial_stage_unclassified | 16756 | 0.693274051086 |

Reconciliation: within-IV (22228) + within-below-IV (67011) + supported cross-IV/below-IV (77541) = 166780. M19R's displayed cross-group total 93,926 combined the 77541 supported cross pairs with **16385** pairs having exactly one missing stage; the remaining **371** missing-missing pairs were omitted from M19R's stage subtotals. M20 reports total stage-unclassified **16756** (16385 + 371), never assigning missing stage to below-IV; total = **183536**. K03 aggregate pair-weighted concordance `0.650063...` differs from primary mean-of-fold C `0.649927...` by `-0.000135673617` because the accepted primary is mean over outer-fold C-indices; the pair-count-weighted sensitivity equals the aggregate pair-instance weighted ratio.

K03 clean prediction ties on comparable pairs: **48** / 183536 (`0.000261529073`), half-credit accounted. Event/censor equal-time pairs: **70**; event/event equal-time pairs excluded by exact convention.

## 5. Complete 12-row clean validation comparison

| ID | Clean primary | Δ vs comparator | Folds W/L/T (nonneg) | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Decision |
|---|---:|---:|---|---:|---:|---:|---:|---|
| R0_UNIFORM | 0.629850836971 | NA | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative reference |
| R1_SHORT_OBSERVED | 0.629555248543 | -0.000296 | 6/9/0 (6/15) | +0.000890 | -0.000185 | -0.000346 | -0.000386 | mechanism_not_promising |
| R2_SHORT_EVENT_EVENT | 0.630715434529 | +0.000865 | 9/6/0 (9/15) | +0.000919 | +0.000605 | +0.000475 | +0.000323 | mechanism_not_promising |
| R3_WITHIN_STAGE | 0.630065706251 | +0.000215 | 6/9/0 (6/15) | +0.000713 | +0.000513 | +0.000215 | +0.000446 | mechanism_not_promising |
| R4_JOINT_OBSERVED | 0.630122861579 | +0.000272 | 8/7/0 (8/15) | +0.000813 | +0.000416 | +0.000370 | +0.000371 | mechanism_not_promising |
| R5_JOINT_EVENT_EVENT | 0.630536670227 | +0.000686 | 9/6/0 (9/15) | +0.000650 | +0.000703 | +0.000831 | +0.000883 | mechanism_not_promising |
| E0_REF_K03 | 0.649927529242 | NA | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative reference |
| E1_K03_SHORT_OBSERVED | 0.649314875532 | -0.000613 | 5/10/0 (5/15) | -0.000394 | -0.000571 | -0.000336 | -0.000396 | ensemble_route_not_passed |
| E2_K03_SHORT_EVENT_EVENT | 0.649576367454 | -0.000351 | 5/9/1 (6/15) | -0.000272 | -0.000315 | +0.000066 | -0.000148 | ensemble_route_not_passed |
| E3_K03_WITHIN_STAGE | 0.650253886537 | +0.000326 | 8/7/0 (8/15) | +0.000374 | +0.000212 | +0.000683 | +0.000447 | ensemble_route_not_passed |
| E4_K03_JOINT_OBSERVED | 0.649668501369 | -0.000259 | 7/8/0 (7/15) | -0.000217 | -0.000367 | -0.000052 | -0.000164 | ensemble_route_not_passed |
| E5_K03_JOINT_EVENT_EVENT | 0.649819174655 | -0.000108 | 7/8/0 (7/15) | -0.000190 | -0.000067 | +0.000522 | +0.000097 | ensemble_route_not_passed |

All 15 outer-fold scores for each row are in `m20_ranker_cv_results.json` and `m20_ensemble_cv_results.json`; `m20_candidate_comparison.csv` is the compact panel table.

## 6. Targeted pair-level diagnostics

Selected targeted comparisons (aggregate over 15 folds of pair-instance weighted concordance; overlapping categories not summed):

| Comparison | Stratum | Pairs | Δ concordance | Net equivalent pairs | Contribution to aggregate | Disagreement fraction | Candidate/ref on disagreed pairs |
|---|---|---:|---:|---:|---:|---:|---|
| R1_SHORT_OBSERVED__minus__R0_UNIFORM | observed_gap_le_365 | 56689 | +0.001588 | +90.0 | +0.00049037 | +0.030341 | +0.5262/+0.4738 |
| R1_SHORT_OBSERVED__minus__R0_UNIFORM | short_event_event_le_365 | 37122 | +0.000054 | +2.0 | +0.00001090 | +0.031248 | +0.5009/+0.4991 |
| R1_SHORT_OBSERVED__minus__R0_UNIFORM | within_initial_stage_supported | 89239 | +0.000538 | +48.0 | +0.00026153 | +0.029180 | +0.5092/+0.4908 |
| R2_SHORT_EVENT_EVENT__minus__R0_UNIFORM | observed_gap_le_365 | 56689 | +0.001005 | +57.0 | +0.00031057 | +0.027783 | +0.5181/+0.4819 |
| R2_SHORT_EVENT_EVENT__minus__R0_UNIFORM | short_event_event_le_365 | 37122 | +0.000404 | +15.0 | +0.00008173 | +0.027935 | +0.5072/+0.4928 |
| R2_SHORT_EVENT_EVENT__minus__R0_UNIFORM | within_initial_stage_supported | 89239 | +0.001009 | +90.0 | +0.00049037 | +0.026020 | +0.5194/+0.4806 |
| R3_WITHIN_STAGE__minus__R0_UNIFORM | observed_gap_le_365 | 56689 | +0.000988 | +56.0 | +0.00030512 | +0.017287 | +0.5286/+0.4714 |
| R3_WITHIN_STAGE__minus__R0_UNIFORM | short_event_event_le_365 | 37122 | +0.000404 | +15.0 | +0.00008173 | +0.017160 | +0.5118/+0.4882 |
| R3_WITHIN_STAGE__minus__R0_UNIFORM | within_initial_stage_supported | 89239 | +0.000919 | +82.0 | +0.00044678 | +0.015173 | +0.5303/+0.4697 |
| R4_JOINT_OBSERVED__minus__R0_UNIFORM | observed_gap_le_365 | 56689 | +0.003563 | +202.0 | +0.00110060 | +0.040008 | +0.5445/+0.4555 |
| R4_JOINT_OBSERVED__minus__R0_UNIFORM | short_event_event_le_365 | 37122 | +0.001724 | +64.0 | +0.00034871 | +0.040461 | +0.5213/+0.4787 |
| R4_JOINT_OBSERVED__minus__R0_UNIFORM | within_initial_stage_supported | 89239 | +0.001793 | +160.0 | +0.00087176 | +0.037898 | +0.5237/+0.4763 |
| R5_JOINT_EVENT_EVENT__minus__R0_UNIFORM | observed_gap_le_365 | 56689 | +0.001870 | +106.0 | +0.00057754 | +0.040396 | +0.5231/+0.4769 |
| R5_JOINT_EVENT_EVENT__minus__R0_UNIFORM | short_event_event_le_365 | 37122 | +0.000539 | +20.0 | +0.00010897 | +0.040030 | +0.5067/+0.4933 |
| R5_JOINT_EVENT_EVENT__minus__R0_UNIFORM | within_initial_stage_supported | 89239 | +0.001748 | +156.0 | +0.00084997 | +0.034649 | +0.5252/+0.4748 |
| E1_K03_SHORT_OBSERVED__minus__E0_REF_K03 | observed_gap_le_365 | 56689 | -0.000079 | -4.5 | -0.00002452 | +0.010743 | +0.4910/+0.4984 |
| E1_K03_SHORT_OBSERVED__minus__E0_REF_K03 | short_event_event_le_365 | 37122 | -0.000620 | -23.0 | -0.00012532 | +0.010829 | +0.4664/+0.5236 |
| E1_K03_SHORT_OBSERVED__minus__E0_REF_K03 | within_initial_stage_supported | 89239 | -0.000140 | -12.5 | -0.00006811 | +0.011352 | +0.4921/+0.5044 |
| E2_K03_SHORT_EVENT_EVENT__minus__E0_REF_K03 | observed_gap_le_365 | 56689 | -0.000335 | -19.0 | -0.00010352 | +0.009878 | +0.4839/+0.5179 |
| E2_K03_SHORT_EVENT_EVENT__minus__E0_REF_K03 | short_event_event_le_365 | 37122 | -0.000498 | -18.5 | -0.00010080 | +0.010183 | +0.4775/+0.5265 |
| E2_K03_SHORT_EVENT_EVENT__minus__E0_REF_K03 | within_initial_stage_supported | 89239 | -0.000314 | -28.0 | -0.00015256 | +0.010321 | +0.4848/+0.5152 |
| E3_K03_WITHIN_STAGE__minus__E0_REF_K03 | observed_gap_le_365 | 56689 | +0.000185 | +10.5 | +0.00005721 | +0.005715 | +0.5108/+0.4784 |
| E3_K03_WITHIN_STAGE__minus__E0_REF_K03 | short_event_event_le_365 | 37122 | +0.000000 | +0.0 | +0.00000000 | +0.005334 | +0.4975/+0.4975 |
| E3_K03_WITHIN_STAGE__minus__E0_REF_K03 | within_initial_stage_supported | 89239 | +0.000762 | +68.0 | +0.00037050 | +0.006197 | +0.5579/+0.4349 |
| E4_K03_JOINT_OBSERVED__minus__E0_REF_K03 | observed_gap_le_365 | 56689 | -0.000053 | -3.0 | -0.00001635 | +0.013795 | +0.4987/+0.5026 |
| E4_K03_JOINT_OBSERVED__minus__E0_REF_K03 | short_event_event_le_365 | 37122 | -0.000795 | -29.5 | -0.00016073 | +0.013469 | +0.4710/+0.5300 |
| E4_K03_JOINT_OBSERVED__minus__E0_REF_K03 | within_initial_stage_supported | 89239 | +0.000594 | +53.0 | +0.00028877 | +0.014512 | +0.5208/+0.4799 |
| E5_K03_JOINT_EVENT_EVENT__minus__E0_REF_K03 | observed_gap_le_365 | 56689 | -0.000265 | -15.0 | -0.00008173 | +0.014165 | +0.4900/+0.5087 |
| E5_K03_JOINT_EVENT_EVENT__minus__E0_REF_K03 | short_event_event_le_365 | 37122 | -0.000444 | -16.5 | -0.00008990 | +0.014250 | +0.4839/+0.5151 |
| E5_K03_JOINT_EVENT_EVENT__minus__E0_REF_K03 | within_initial_stage_supported | 89239 | +0.000459 | +41.0 | +0.00022339 | +0.013705 | +0.5172/+0.4836 |
| R4_JOINT_OBSERVED__minus__R5_JOINT_EVENT_EVENT | observed_gap_le_365 | 56689 | +0.001693 | +96.0 | +0.00052306 | +0.031011 | +0.5273/+0.4727 |
| R4_JOINT_OBSERVED__minus__R5_JOINT_EVENT_EVENT | short_event_event_le_365 | 37122 | +0.001185 | +44.0 | +0.00023973 | +0.031464 | +0.5188/+0.4812 |
| R4_JOINT_OBSERVED__minus__R5_JOINT_EVENT_EVENT | within_initial_stage_supported | 89239 | +0.000045 | +4.0 | +0.00002179 | +0.028889 | +0.5008/+0.4992 |
| E4_K03_JOINT_OBSERVED__minus__E5_K03_JOINT_EVENT_EVENT | observed_gap_le_365 | 56689 | +0.000212 | +12.0 | +0.00006538 | +0.011360 | +0.5062/+0.4876 |
| E4_K03_JOINT_OBSERVED__minus__E5_K03_JOINT_EVENT_EVENT | short_event_event_le_365 | 37122 | -0.000350 | -13.0 | -0.00007083 | +0.011395 | +0.4811/+0.5118 |
| E4_K03_JOINT_OBSERVED__minus__E5_K03_JOINT_EVENT_EVENT | within_initial_stage_supported | 89239 | +0.000134 | +12.0 | +0.00006538 | +0.011452 | +0.5005/+0.4887 |

Full per-model and comparison diagnostics for all base and cross-decompositions (event/event × gap, event/censor × gap, within-stage × gap) are in `m20_targeted_pair_results.json`. Exhaustive disjoint partitions reconstruct overall pair counts and concordance for every model (see `disjoint_partition_reconciliation`).

## 7. Bootstrap uncertainty

| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T | Valid replicates |
|---|---:|---:|---:|---|---:|---|---:|
| R1_SHORT_OBSERVED − R0_UNIFORM | -0.000295588428 | -0.000329078177 | 0.001379013723 | [-0.003103456765, +0.002419310331] | 0.4070 | 6/9/0 | 2000/2000 |
| R2_SHORT_EVENT_EVENT − R0_UNIFORM | +0.000864597558 | +0.000876828187 | 0.001262902476 | [-0.001600962949, +0.003377856750] | 0.7640 | 9/6/0 | 2000/2000 |
| R3_WITHIN_STAGE − R0_UNIFORM | +0.000214869281 | +0.000210942019 | 0.000862296802 | [-0.001481878709, +0.001876018215] | 0.5995 | 6/9/0 | 2000/2000 |
| R4_JOINT_OBSERVED − R0_UNIFORM | +0.000272024609 | +0.000237545269 | 0.001824524181 | [-0.003360834602, +0.003900773077] | 0.5690 | 8/7/0 | 2000/2000 |
| R5_JOINT_EVENT_EVENT − R0_UNIFORM | +0.000685833256 | +0.000686173694 | 0.001770443064 | [-0.002809453922, +0.004160163990] | 0.6555 | 9/6/0 | 2000/2000 |
| E1_K03_SHORT_OBSERVED − E0_REF_K03 | -0.000612653710 | -0.000629666039 | 0.000579388332 | [-0.001752712430, +0.000464326200] | 0.1430 | 5/10/0 | 2000/2000 |
| E2_K03_SHORT_EVENT_EVENT − E0_REF_K03 | -0.000351161788 | -0.000341718298 | 0.000546747311 | [-0.001393693735, +0.000681071767] | 0.2770 | 5/9/1 | 2000/2000 |
| E3_K03_WITHIN_STAGE − E0_REF_K03 | +0.000326357295 | +0.000331076686 | 0.000427953374 | [-0.000481813432, +0.001153524340] | 0.7740 | 8/7/0 | 2000/2000 |
| E4_K03_JOINT_OBSERVED − E0_REF_K03 | -0.000259027873 | -0.000264888959 | 0.000752303568 | [-0.001725841608, +0.001206852737] | 0.3620 | 7/8/0 | 2000/2000 |
| E5_K03_JOINT_EVENT_EVENT − E0_REF_K03 | -0.000108354587 | -0.000095998653 | 0.000760297368 | [-0.001547530015, +0.001396772036] | 0.4435 | 7/8/0 | 2000/2000 |
| R4_JOINT_OBSERVED − R5_JOINT_EVENT_EVENT | -0.000413808648 | -0.000448628425 | 0.001410242650 | [-0.003197127078, +0.002271099851] | 0.3705 | 5/10/0 | 2000/2000 |
| E4_K03_JOINT_OBSERVED − E5_K03_JOINT_EVENT_EVENT | -0.000150673286 | -0.000168890307 | 0.000622095712 | [-0.001434477648, +0.001047261862] | 0.3950 | 7/8/0 | 2000/2000 |

Paired patient-level stratified bootstrap: B=2000, seed=3201, valid/skipped frozen-fold replicates `2000/0`; common patient weights across models/repeats; fixed OOF predictions; frequencies are not posterior probabilities. Targeted-stratum bootstrap intervals and valid replicate counts are in `m20_paired_comparisons.json`.

## 8. Effective pair weights and coefficient stability

| Ranker | Mean pairs | ESS mean / fraction of pairs | Patient Gini mean | Top 1% share mean | Top 5% share mean | Event/event weight share | Stage IV within share |
|---|---:|---|---:|---:|---:|---:|---:|
| R0_UNIFORM | 196398.5 | 196398.5 / 1.000000 | 0.234587 | 0.015816 | 0.076894 | 0.430728 | 0.121073 |
| R1_SHORT_OBSERVED | 196398.5 | 172493.2 / 0.878282 | 0.257490 | 0.016261 | 0.079412 | 0.487524 | 0.119793 |
| R2_SHORT_EVENT_EVENT | 196398.5 | 157985.1 / 0.804412 | 0.313852 | 0.017917 | 0.087262 | 0.573046 | 0.117832 |
| R3_WITHIN_STAGE | 196398.5 | 184228.7 / 0.938035 | 0.246278 | 0.016652 | 0.080276 | 0.435290 | 0.153085 |
| R4_JOINT_OBSERVED | 196398.5 | 162429.6 / 0.827042 | 0.269975 | 0.017008 | 0.082894 | 0.492086 | 0.151805 |
| R5_JOINT_EVENT_EVENT | 196398.5 | 149112.4 / 0.759237 | 0.324193 | 0.018646 | 0.090437 | 0.577608 | 0.149843 |

Effective sample size is a concentration diagnostic only and is not an independent sample size. All pair weights are nonnegative and sum to one; each conditional loss is separately normalized; component-owned weight sums sum to one.

| Ranker | Coefficient L2 mean | Fold-to-fold Pearson mean/min/max | Fold-to-fold Spearman mean/min/max | Features ≥80% sign consistent |
|---|---:|---|---|---:|
| R0_UNIFORM | 0.231933 | +0.910192 / +0.872755 / +0.944195 | +0.878174 / +0.818665 / +0.923320 | 122/143 |
| R1_SHORT_OBSERVED | 0.207738 | +0.906107 / +0.867457 / +0.943947 | +0.866719 / +0.798068 / +0.918488 | 116/143 |
| R2_SHORT_EVENT_EVENT | 0.197596 | +0.907675 / +0.866914 / +0.946990 | +0.868114 / +0.802001 / +0.922659 | 114/143 |
| R3_WITHIN_STAGE | 0.232668 | +0.910807 / +0.875019 / +0.942912 | +0.877303 / +0.820025 / +0.923913 | 122/143 |
| R4_JOINT_OBSERVED | 0.208605 | +0.906812 / +0.865573 / +0.942724 | +0.866881 / +0.804381 / +0.921522 | 115/143 |
| R5_JOINT_EVENT_EVENT | 0.198408 | +0.908267 / +0.865073 / +0.945411 | +0.867185 / +0.800431 / +0.920166 | 117/143 |

Per-fold coefficient correlations against R0, norms and detailed optimization convergence/gradient diagnostics are in `m20_coefficient_stability.json` and `m20_effective_weight_diagnostics.json`.

## 9. Robustness, schedule and pseudo-domain summaries

Worst-score deltas use candidate minimum scenario score minus reference minimum scenario score; minima may come from different scenarios. Paired minimum scenario-specific deltas are reported separately in `m20_robustness_results.json` and `m20_schedule_results.json`.

| Model | Worst frozen score Δ | Worst paired frozen Δ | Mean frozen Δ | Worst schedule score Δ | Worst paired schedule Δ | Mean schedule Δ | Invariant scenario count |
|---|---:|---:|---:|---:|---:|---:|---:|
| R0_UNIFORM | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/26 |
| R1_SHORT_OBSERVED | +0.000890 | -0.001680 | -0.000185 | -0.000346 | -0.000949 | -0.000386 | 6/26 |
| R2_SHORT_EVENT_EVENT | +0.000919 | +0.000037 | +0.000605 | +0.000475 | -0.000265 | +0.000323 | 6/26 |
| R3_WITHIN_STAGE | +0.000713 | +0.000040 | +0.000513 | +0.000215 | +0.000140 | +0.000446 | 6/26 |
| R4_JOINT_OBSERVED | +0.000813 | -0.000983 | +0.000416 | +0.000370 | -0.000194 | +0.000371 | 6/26 |
| R5_JOINT_EVENT_EVENT | +0.000650 | -0.000173 | +0.000703 | +0.000831 | +0.000497 | +0.000883 | 6/26 |
| E0_REF_K03 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/26 |
| E1_K03_SHORT_OBSERVED | -0.000394 | -0.001269 | -0.000571 | -0.000336 | -0.000595 | -0.000396 | 6/26 |
| E2_K03_SHORT_EVENT_EVENT | -0.000272 | -0.000715 | -0.000315 | +0.000066 | -0.000554 | -0.000148 | 6/26 |
| E3_K03_WITHIN_STAGE | +0.000374 | -0.000018 | +0.000212 | +0.000683 | +0.000159 | +0.000447 | 6/26 |
| E4_K03_JOINT_OBSERVED | -0.000217 | -0.001301 | -0.000367 | -0.000052 | -0.000426 | -0.000164 | 6/26 |
| E5_K03_JOINT_EVENT_EVENT | -0.000190 | -0.000561 | -0.000067 | +0.000522 | -0.000167 | +0.000097 | 6/26 |

Pseudo-domain descriptive analysis is in `m20_domain_diagnostics.json`; within-domain C and opposite-domain cross-pair concordance are reported separately and are not independent trial populations or selection targets.

## 10. Locked decision assessment

### 10.1 Standalone mechanism qualification (R1–R5 vs R0)

| Ranker | Clean Δ | Nonneg folds | Positive repeats | Targeted strata Δ | Mechanism promising | Failed checks |
|---|---:|---:|---:|---|---|---|
| R1_SHORT_OBSERVED | -0.000295588428 | 6/15 | 0/3 | observed_gap_le_365=+0.001588 | False | clean_standalone_delta_gate, nonnegative_fold_gate, positive_repeat_gate, targeted_stratum_gate |
| R2_SHORT_EVENT_EVENT | +0.000864597558 | 9/15 | 2/3 | short_event_event_le_365=+0.000404 | False | clean_standalone_delta_gate, targeted_stratum_gate |
| R3_WITHIN_STAGE | +0.000214869281 | 6/15 | 2/3 | within_initial_stage_supported=+0.000919 | False | clean_standalone_delta_gate, nonnegative_fold_gate, targeted_stratum_gate |
| R4_JOINT_OBSERVED | +0.000272024609 | 8/15 | 2/3 | observed_gap_le_365=+0.003563; within_initial_stage_supported=+0.001793 | False | clean_standalone_delta_gate, nonnegative_fold_gate |
| R5_JOINT_EVENT_EVENT | +0.000685833256 | 9/15 | 2/3 | short_event_event_le_365=+0.000539; within_initial_stage_supported=+0.001748 | False | clean_standalone_delta_gate, targeted_stratum_gate |

### 10.2 Ensemble qualification (E1–E5 vs E0)

| Ensemble | Clean Δ | Folds nonneg | Positive repeats | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Route passed |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| E1_K03_SHORT_OBSERVED | -0.000612653710 | 5/15 | 0/3 | -0.000394436997 | -0.000571243584 | -0.000336002137 | -0.000395958383 | False | False | False |
| E2_K03_SHORT_EVENT_EVENT | -0.000351161788 | 6/15 | 0/3 | -0.000272361059 | -0.000314521591 | +0.000065602207 | -0.000148440030 | False | False | False |
| E3_K03_WITHIN_STAGE | +0.000326357295 | 8/15 | 3/3 | +0.000373872478 | +0.000212266866 | +0.000683089483 | +0.000447321756 | False | False | False |
| E4_K03_JOINT_OBSERVED | -0.000259027873 | 7/15 | 2/3 | -0.000217413758 | -0.000367113101 | -0.000051911545 | -0.000163520678 | False | False | False |
| E5_K03_JOINT_EVENT_EVENT | -0.000108354587 | 7/15 | 1/3 | -0.000189994500 | -0.000066592846 | +0.000522474615 | +0.000097040479 | False | False | False |

**Principal status:** `M20_NEGATIVE_SCREENING_RESULT`. No status authorizes deployment, submission or promotion.

## 11. Resources, limitations and next action

- Measured campaign context: prepare `49.29` s, verification `0.03` s, Stage 0/reference `2.15` s, fold execution `61.58` s; first complete fold `4.09` s.
- CPU-only, one worker, BLAS/OpenMP threads capped; entire private checkpoints under ignored `artifacts/m20/`; committed reports aggregate-only with no patient identifiers.
- Limitations: post-hoc exploratory hypothesis; adaptive development reuse; fixed-OOF bootstrap excludes refitting and selection uncertainty; no trial outcomes or trial distribution; stresses are hypothetical registry perturbations; repeated folds are not independent; no independent confirmation remains after K04; multiple comparisons are disclosed; no clinical/causal claim.
- Recommended next action: Architect review and separate Owner authorization. If negative, do not tune thresholds or expand panel; the next separately authorized question would be a materially different representation (H2/H3) or normalization (H4), not another pair-weight sweep.

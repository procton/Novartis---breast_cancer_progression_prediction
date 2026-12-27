# M21.2 — Explicit Complementarity Survival Ranking

**Principal status:** `M21_2_NEGATIVE_SCREENING_RESULT`

**Starting checkpoint:** `890adc5bde11cac33d956ec30726cb585d82b95e`

**Config SHA-256:** `941f12e833c988e78b2a0cb9f4d75f6cbc3c1a878ef08b9969f315d292927df0`

**Experiment fingerprint:** `259568497aa48ba92250b298b03517866e137e2ab2e6a8940094bca73eeeeeea`

**Deployment disposition:** K03/K04.1a unchanged; no automatic promotion, notebook or submission

## 1. Executive summary

- M21.1a evidence corrections: **PASS**; original scientific conclusions remain valid; no validation leakage.
- Novelty gate: **DISTINCT_EXPERIMENT_NOT_MATHEMATICALLY_EQUIVALENT**; equivalent historical experiment found: `False`.
- Objective verification: **PASS**, 24 synthetic checks passed before real survival fitting.
- Historical reference reconstruction: **PASS**; AB diagnostic primary `0.644875830891`; K03 clean `0.649927529242`.
- Complete panel: **24 evaluation rows** = 12 standalone rankers (F/M/C/P × G0/G7/G8) + 12 fixed equal-third ensembles, all 15 frozen outer folds and all 30 validation-only stress scenarios.
- Principal status: **`M21_2_NEGATIVE_SCREENING_RESULT`**.

## 2. Scope and integrity controls

- CPU-only; frozen 974-patient M3 development partition (515 events / 459 censored); 15 outer folds (repeat seeds 2027/2028/2029 × 5); 3 accepted inner folds per outer-training partition; confirmation partition and hidden test untouched; no full-1,146 refit.
- No GPU/CUDA/Torch/TensorFlow; no new dependencies; no external data/models; no network; no notebook execution/generation; no submission; no leaderboard optimization; no new clinical features; no masked identity inference; no acquisition-sensitive predictors.
- No weight/penalty/hyperparameter/seed/temperature/offset-multiplier search; thresholds frozen before survival results; no adaptive candidate expansion; no changes to K03/K04.1a; hash-locked README/ARCHITECTURE/VALIDATION preserved byte-unchanged.
- Training offsets are cross-fitted on accepted inner folds; outer-validation covariates only are stressed under all 30 scenarios; clean-fitted states reused; outcomes unchanged; no stressed refit and no training offset regeneration under stress.

## 3. M21.1a corrections and objective verification

- M21.1a corrected historical provenance in versioned reports without changing any scientific payload; equivalent-pair arithmetic corrected (E00 vs AB +935.5, E01 vs AB +877.5, E01 vs E00 -58.0); training-only standardization verified with adversarial validation mutation tests.
- Synthetic verification passed 24 checks: pair conventions, inner-group isolation, cross-group exclusion, complete cross-fit coverage/no self-outcome exposure, training-only preprocessing/normalization, zero-offset reduction and authoritative parity, constant-offset cancellation, offset sign/gradient behavior, extreme-margin stability, non-finite fail-closed, convexity for all three penalties, analytical finite-difference gradients, projected-geometry equivalence, clinical-block mapping equivalence, permutation integrity/determinism, query/row/batch invariance, fitted-state immutability/reload and optimizer convergence.

## 4. Cross-fit and pair support

- Inner A/B cross-fit integrity: **PASS** across 15 folds; exactly 3 inner folds; one cross-fitted A/B vector per outer-training patient; outer-validation and confirmation patients excluded; M19 inner A/B parity exact within tolerance; component C never used in offset.
- Pair support total across 15 folds: full outer-training comparable pairs `2945978`, within-inner-group retained `979950`, excluded cross-group `1966028`, overall retained fraction `0.332640`.
- M/C/P controls use exactly the same retained within-group pair set per fold; uniform global mean over all retained pairs, not equal group weighting; no validation outcomes used to choose pair support.

## 5. Complete 24-row clean comparison

| Candidate | Panel | Role | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen Δ (global ref) | Mean frozen Δ (global ref) | Worst schedule Δ (global ref) | Mean schedule Δ (global ref) | Decision |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| F0_FULL_ORIGINAL | ranker | F | 0.629850836971 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | historical_full_pair_reference |
| F7_FULL_PROJECTED | ranker | F | 0.637168646237 | +0.007318 | 13/15 | 3/3 | 13/2/0 | +0.007663 | +0.007782 | +0.008232 | +0.007407 | historical_full_pair_reference |
| F8_FULL_CLINICAL | ranker | F | 0.634927207686 | +0.005076 | 13/15 | 3/3 | 13/2/0 | +0.005384 | +0.005100 | +0.005561 | +0.005195 | historical_full_pair_reference |
| M0_MATCHED_ORIGINAL | ranker | M | 0.629666306148 | -0.000185 | 6/15 | 0/3 | 5/9/1 | +0.000433 | +0.000039 | -0.000161 | +0.000027 | matched_within_pair_no_offset_control |
| M7_MATCHED_PROJECTED | ranker | M | 0.637116232832 | -0.000052 | 8/15 | 2/3 | 8/7/0 | +0.007756 | +0.007820 | +0.008149 | +0.007374 | matched_within_pair_no_offset_control |
| M8_MATCHED_CLINICAL | ranker | M | 0.634859698906 | -0.000068 | 8/15 | 1/3 | 6/7/2 | +0.005258 | +0.005130 | +0.005603 | +0.005258 | matched_within_pair_no_offset_control |
| C0_COMPLEMENTARY_ORIGINAL | ranker | C | 0.582725820447 | -0.046940 | 0/15 | 0/3 | 0/15/0 | -0.052533 | -0.048485 | -0.049093 | -0.047932 | offset_complementarity_candidate |
| C7_COMPLEMENTARY_PROJECTED | ranker | C | 0.588223008759 | -0.048893 | 0/15 | 0/3 | 0/15/0 | -0.046458 | -0.041980 | -0.042663 | -0.041863 | offset_complementarity_candidate |
| C8_COMPLEMENTARY_CLINICAL | ranker | C | 0.585217656724 | -0.049642 | 0/15 | 0/3 | 0/15/0 | -0.049462 | -0.045665 | -0.046046 | -0.045082 | offset_complementarity_candidate |
| P0_PERMUTED_ORIGINAL | ranker | P | 0.626806163359 | -0.002860 | 4/15 | 0/3 | 4/11/0 | -0.003191 | -0.002653 | -0.002852 | -0.002814 | permuted_offset_negative_control |
| P7_PERMUTED_PROJECTED | ranker | P | 0.634033912054 | -0.003082 | 4/15 | 0/3 | 4/11/0 | +0.004499 | +0.005026 | +0.004536 | +0.004502 | permuted_offset_negative_control |
| P8_PERMUTED_CLINICAL | ranker | P | 0.631481001241 | -0.003379 | 3/15 | 0/3 | 3/12/0 | +0.003648 | +0.002437 | +0.002096 | +0.002366 | permuted_offset_negative_control |
| E_F0 | ensemble | F | 0.649927529242 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | historical_full_pair_reference_K03 |
| E_F7 | ensemble | F | 0.649877994998 | -0.000050 | 9/15 | 1/3 | 9/6/0 | +0.001050 | +0.000180 | +0.000387 | +0.000049 | historical_full_pair_reference |
| E_F8 | ensemble | F | 0.649753677744 | -0.000174 | 4/15 | 1/3 | 4/11/0 | +0.000501 | -0.000017 | +0.000270 | +0.000108 | historical_full_pair_reference |
| E_M0 | ensemble | M | 0.649775365042 | -0.000152 | 7/15 | 0/3 | 6/8/1 | -0.000040 | +0.000009 | -0.000136 | +0.000020 | matched_within_pair_no_offset_control |
| E_M7 | ensemble | M | 0.650021516547 | +0.000144 | 9/15 | 3/3 | 9/6/0 | +0.001035 | +0.000256 | +0.000556 | +0.000162 | matched_within_pair_no_offset_control |
| E_M8 | ensemble | M | 0.649849531200 | +0.000096 | 9/15 | 2/3 | 8/6/1 | +0.000405 | +0.000077 | +0.000285 | +0.000218 | matched_within_pair_no_offset_control |
| E_C0 | ensemble | C | 0.645286548727 | -0.004489 | 4/15 | 0/3 | 4/11/0 | -0.003177 | -0.004292 | -0.002757 | -0.004051 | ensemble_route_or_mechanism_not_qualified |
| E_C7 | ensemble | C | 0.646132294432 | -0.003889 | 4/15 | 0/3 | 4/11/0 | -0.001580 | -0.003126 | -0.001694 | -0.003143 | ensemble_route_or_mechanism_not_qualified |
| E_C8 | ensemble | C | 0.645899323833 | -0.003950 | 3/15 | 0/3 | 3/12/0 | -0.002961 | -0.003958 | -0.002449 | -0.003722 | ensemble_route_or_mechanism_not_qualified |
| E_P0 | ensemble | P | 0.649013479306 | -0.000762 | 4/15 | 0/3 | 4/11/0 | -0.000418 | -0.000797 | -0.000956 | -0.000885 | permuted_offset_negative_control |
| E_P7 | ensemble | P | 0.648819800967 | -0.001202 | 4/15 | 0/3 | 4/11/0 | -0.000193 | -0.000757 | -0.000667 | -0.000854 | permuted_offset_negative_control |
| E_P8 | ensemble | P | 0.648782152501 | -0.001067 | 3/15 | 0/3 | 3/12/0 | -0.000671 | -0.000884 | -0.000804 | -0.000945 | permuted_offset_negative_control |

Standalone primary is raw linear risk; ensemble primary is the final accepted equal-third training-reference step-ECDF score. G0=isotropic Ridge on X; G7=expanded [X, XB] equivalent to generalized penalty (I+B B^T)^-1 on X; G8=fixed clinical-block diagonal Ridge lambda 0.5 on direct clinical baseline columns and 1.0 otherwise. Offset o_i=a_i+b_i uses cross-fitted inner ECDF A+B predictions; permuted offsets use fixed seed 20261228 jointly within inner groups.

## 6. Primary scientific, deployment and matched contrasts

| Contrast | Categories | Clean Δ | Fold W/L/T | Nonneg | Pos repeats | Bootstrap 95% CI | P(Δ>0) | Worst frozen Δ | Mean frozen Δ | Net equiv pairs |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| E_C7 − E_M7 | true_crossfitted_offset_effect | -0.003889222115 | 4/11/0 | 4/15 | 0/3 | [-0.009389, +0.001913] | 0.1015 | -0.002615288665 | -0.003382412038 | -723.5 |
| E_C7 − E_P7 | true_offset_minus_permuted_offset | -0.002687506535 | 7/8/0 | 7/15 | 0/3 | [-0.008556, +0.003494] | 0.1975 | -0.001387613651 | -0.002368920922 | -503.0 |
| E_C7 − E_F7 | candidate_minus_corresponding_full_pair | -0.003745700566 | 5/10/0 | 5/15 | 0/3 | [-0.009132, +0.002075] | 0.1110 | -0.002629807848 | -0.003306200450 | -697.0 |
| E_C7 − E_F0 | marginal_contribution_vs_K03_E_F0 | -0.003795234810 | 5/10/0 | 5/15 | 0/3 | [-0.009448, +0.001927] | 0.1005 | -0.001580278704 | -0.003126416835 | -713.0 |
| E_C8 − E_M8 | true_crossfitted_offset_effect | -0.003950207368 | 3/12/0 | 3/15 | 0/3 | [-0.009435, +0.001755] | 0.0945 | -0.003366593666 | -0.004035696840 | -733.0 |
| E_C8 − E_P8 | true_offset_minus_permuted_offset | -0.002882828668 | 5/10/0 | 5/15 | 0/3 | [-0.008450, +0.003153] | 0.1740 | -0.002290697688 | -0.003074007077 | -537.0 |
| E_C8 − E_F8 | candidate_minus_corresponding_full_pair | -0.003854353911 | 3/12/0 | 3/15 | 0/3 | [-0.009374, +0.001882] | 0.0985 | -0.003461859759 | -0.003941186252 | -716.5 |
| E_C8 − E_F0 | marginal_contribution_vs_K03_E_F0 | -0.004028205409 | 5/10/0 | 5/15 | 0/3 | [-0.009174, +0.001443] | 0.0795 | -0.002961344580 | -0.003958364925 | -754.5 |
| E_C0 − E_M0 | true_crossfitted_offset_effect | -0.004488816315 | 4/11/0 | 4/15 | 0/3 | [-0.009508, +0.000654] | 0.0490 | -0.003136838804 | -0.004300386678 | -836.5 |
| E_C0 − E_P0 | true_offset_minus_permuted_offset | -0.003726930579 | 4/10/1 | 5/15 | 0/3 | [-0.008877, +0.001546] | 0.0910 | -0.002758647180 | -0.003494179285 | -694.0 |
| E_C0 − E_F0 | marginal_contribution_vs_K03_E_F0 | -0.004640980515 | 4/11/0 | 4/15 | 0/3 | [-0.009656, +0.000608] | 0.0400 | -0.003176993684 | -0.004291525753 | -864.5 |
| C7_COMPLEMENTARY_PROJECTED − M7_MATCHED_PROJECTED | true_crossfitted_offset_effect | -0.048893224073 | 0/15/0 | 0/15 | 0/3 | [-0.065014, -0.032380] | 0.0000 | -0.054214252714 | -0.049800073570 | -9000.0 |
| C7_COMPLEMENTARY_PROJECTED − F7_FULL_PROJECTED | candidate_minus_corresponding_full_pair | -0.048945637478 | 0/15/0 | 0/15 | 0/3 | [-0.064954, -0.032443] | 0.0000 | -0.054121355485 | -0.049762221591 | -9009.0 |
| P7_PERMUTED_PROJECTED − M7_MATCHED_PROJECTED | arbitrary_offset_variation_effect | -0.003082320778 | 4/11/0 | 4/15 | 0/3 | [-0.006733, +0.000334] | 0.0410 | -0.003256864848 | -0.002794339201 | -560.0 |
| M7_MATCHED_PROJECTED − F7_FULL_PROJECTED | pair_coverage_effect_restricted_minus_full | -0.000052413405 | 8/7/0 | 8/15 | 2/3 | [-0.000663, +0.000587] | 0.4325 | +0.000092897229 | +0.000037851979 | -9.0 |

Paired patient-level stratified bootstrap: B=2000, seed=3201, fixed OOF predictions, common patient weights across all models/repeats; valid replicates `2000`, invalid/skipped `0`. Frequencies are not posterior probabilities and do not establish independent confirmation. Full 34 mandatory comparisons are in `m21_2_matched_comparisons.json` and `m21_2_paired_comparisons.json`.

## 7. A/B complementarity and margin bins

- AB diagnostic primary `0.644875830891`; K03 E_F0 `0.649927529242`; reproduction checks passed: `True`.

| Ensemble | Clean C | Ensemble vs AB recovered/lost/net | Ensemble vs K03 recovered/lost/net | Ensemble corrects AB errors | Ensemble reverses correct AB | Spearman vs AB (primary) |
|---|---:|---|---|---:|---:|---:|
| E_F0 | 0.649927529242 | 7725.5/6790.0/+935.5 | 0.0/0.0/+0.0 | 7685 | 6759 | 0.962937 |
| E_F7 | 0.649877994998 | 6792.5/5873.0/+919.5 | 2310.0/2326.0/-16.0 | 6758 | 5838 | 0.970282 |
| E_F8 | 0.649753677744 | 7065.5/6168.0/+897.5 | 1519.5/1557.5/-38.0 | 7029 | 6133 | 0.968437 |
| E_M0 | 0.649775365042 | 7719.0/6811.5/+907.5 | 180.0/208.0/-28.0 | 7676 | 6777 | 0.962756 |
| E_M7 | 0.650021516547 | 6827.5/5881.5/+946.0 | 2317.5/2307.0/+10.5 | 6790 | 5846 | 0.970155 |
| E_M8 | 0.649849531200 | 7088.0/6174.0/+914.0 | 1534.0/1555.5/-21.5 | 7056 | 6140 | 0.968351 |
| E_C0 | 0.645286548727 | 10916.0/10845.0/+71.0 | 5125.5/5990.0/-864.5 | 10879 | 10809 | 0.923894 |
| E_C7 | 0.646132294432 | 10731.5/10509.0/+222.5 | 5720.0/6433.0/-713.0 | 10693 | 10474 | 0.926230 |
| E_C8 | 0.645899323833 | 10763.5/10582.5/+181.0 | 5360.5/6115.0/-754.5 | 10728 | 10552 | 0.926104 |
| E_P0 | 0.649013479306 | 7749.5/6984.5/+765.0 | 1954.5/2125.0/-170.5 | 7713 | 6951 | 0.961710 |
| E_P7 | 0.648819800967 | 6876.5/6151.0/+725.5 | 3080.5/3290.5/-210.0 | 6839 | 6117 | 0.969025 |
| E_P8 | 0.648782152501 | 7115.0/6397.0/+718.0 | 2467.5/2685.0/-217.5 | 7076 | 6369 | 0.967236 |

Margin bins use absolute AB average-score margin |AB_i-AB_j| in fixed bins [0,0.025), [0.025,0.05), [0.05,0.10), [0.10,0.20), [0.20,1.00]. Full candidate-by-bin support, AB/K03/candidate concordance, recovered/lost/net equivalent pairs and limitations are in `m21_2_ab_margin_decomposition.json`. Margin bins are never used for fitting, weighting or routing.

## 8. Robustness and schedule summary (selected primary contrasts)

| Contrast | Worst frozen score Δ | Mean frozen Δ | Worst schedule score Δ | Mean schedule Δ | Worst M21 stress Δ |
|---|---:|---:|---:|---:|---:|
| E_C7 − E_M7 | -0.002615288665 | -0.003382412038 | -0.002249845384 | -0.003305136517 | -0.001909130527 |
| E_C7 − E_P7 | -0.001387613651 | -0.002368920922 | -0.001027338811 | -0.002289670267 | -0.001343463432 |
| E_C7 − E_F7 | -0.002629807848 | -0.003306200450 | -0.002080851818 | -0.003192771609 | -0.002018463313 |
| E_C7 − E_F0 | -0.001580278704 | -0.003126416835 | -0.001694016066 | -0.003143279196 | -0.002754818782 |
| E_C8 − E_M8 | -0.003366593666 | -0.004035696840 | -0.002734071278 | -0.003939918372 | -0.002086376739 |
| E_C8 − E_F0 | -0.002961344580 | -0.003958364925 | -0.002448864782 | -0.003722388645 | -0.002577719607 |

All 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 M21 representation stresses) evaluated validation-only with clean-fitted states; actual-prediction invariant scenarios are reported per model and not counted as independent robustness evidence. Scenario-specific equivalent-pair changes are in `m21_2_robustness_results.json` and schedule details in `m21_2_schedule_results.json`.

## 9. Surrogate versus deployed-score diagnostics

- The training objective uses linear component-C margins plus normalized A/B offsets; deployment uses three independent training-reference step-ECDF normalized component scores in a fixed arithmetic average. This is intentionally not mathematically identical; diagnostics measure the discrepancy and do not adapt multiplier/temperature.
- Offset diagnostics: inner cross-fitted mean o across folds `1.005041`; outer validation mean A+B `1.002659`; all permutation fingerprints verified `True`.
- Per-fold, per-candidate raw/normalized score SD, pair-margin distributions, relative margin scales, saturation/extreme-margin fractions, training surrogate vs deployed ordering, Spearman, pair disagreement, ECDF tie-excess, training-reference support and inner-vs-outer A/B scale changes are in `m21_2_surrogate_scale_diagnostics.json` and `m21_2_offset_diagnostics.json`.

## 10. Prospective decision evaluation

**Principal status:** `M21_2_NEGATIVE_SCREENING_RESULT`. Automatic deployment authorized: `False`; thresholds unchanged after results: `True`.

### Mechanism qualification (E_C0/E_C7/E_C8 vs matched, permuted and full-pair references)

| Ensemble | Δ vs matched | Δ vs permuted | Δ vs full | Nonneg folds vs matched | Pos repeats vs matched | Net equiv pairs vs matched | Worst frozen Δ vs full | Mean frozen Δ vs full | Mean schedule Δ vs full | Qualifies | Failed checks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E_C0 | -0.004488816315 | -0.003726930579 | -0.004640980515 | 4/15 | 0/3 | -836.5 | -0.003176993684 | -0.004291525753 | -0.004050960016 | False | clean_delta_vs_matched_gate, clean_delta_vs_permuted_gate, nonnegative_folds_vs_matched_gate, positive_repeats_vs_matched_gate, positive_net_equivalent_pairs_vs_matched_gate, clean_delta_vs_full_pair_gate, worst_frozen_score_delta_vs_full_pair_gate, mean_frozen_score_delta_vs_full_pair_gate, mean_schedule_score_delta_vs_full_pair_gate |
| E_C7 | -0.003889222115 | -0.002687506535 | -0.003745700566 | 4/15 | 0/3 | -723.5 | -0.002629807848 | -0.003306200450 | -0.003192771609 | False | clean_delta_vs_matched_gate, clean_delta_vs_permuted_gate, nonnegative_folds_vs_matched_gate, positive_repeats_vs_matched_gate, positive_net_equivalent_pairs_vs_matched_gate, clean_delta_vs_full_pair_gate, worst_frozen_score_delta_vs_full_pair_gate, mean_frozen_score_delta_vs_full_pair_gate, mean_schedule_score_delta_vs_full_pair_gate |
| E_C8 | -0.003950207368 | -0.002882828668 | -0.003854353911 | 3/15 | 0/3 | -733.0 | -0.003461859759 | -0.003941186252 | -0.003830412837 | False | clean_delta_vs_matched_gate, clean_delta_vs_permuted_gate, nonnegative_folds_vs_matched_gate, positive_repeats_vs_matched_gate, positive_net_equivalent_pairs_vs_matched_gate, clean_delta_vs_full_pair_gate, worst_frozen_score_delta_vs_full_pair_gate, mean_frozen_score_delta_vs_full_pair_gate, mean_schedule_score_delta_vs_full_pair_gate |

### Deployment routes (E_C0/E_C7/E_C8 vs E_F0/K03)

| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen Δ | Mean frozen Δ | Worst schedule Δ | Mean schedule Δ | Worst M21 stress Δ | Route A | Route B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| E_C0 | -0.004640980515 | 4/15 | 0/3 | -0.003176993684 | -0.004291525753 | -0.002757407986 | -0.004050960016 | -0.002780371374 | False | False |
| E_C7 | -0.003795234810 | 5/15 | 0/3 | -0.001580278704 | -0.003126416835 | -0.001694016066 | -0.003143279196 | -0.002754818782 | False | False |
| E_C8 | -0.004028205409 | 5/15 | 0/3 | -0.002961344580 | -0.003958364925 | -0.002448864782 | -0.003722388645 | -0.002577719607 | False | False |

## 11. Resources, limitations and next action

- Measured campaign runtime, first complete outer fold probe and peak memory are recorded in `m21_2_runtime_resources.json`; this scientific report contains no run-dependent timing text so it regenerates deterministically.
- CPU-only, one worker, BLAS/OpenMP capped; private ignored checksummed checkpoints under `artifacts/m21_2/`; committed reports are aggregate-only with no patient identifiers or patient-level arrays.
- Limitations: repeated reuse of frozen development outcomes across many historical milestones; correlated overlapping folds; fixed-OOF bootstrap omits refitting/preprocessing/penalty/offset uncertainty; multiple comparisons; single-permutation negative control; unobserved trial generalization; no independent confirmation remains; bootstrap frequencies are not posterior probabilities; no clinical, causal or official combined-score claims.
- Stop condition: M21.2 is the only authorized new research campaign; no M22, no toxicity representation learning, no ECDF modification, no routing, no mechanism combination, no weight/offset/temperature/penalty search, no full-data refit, no confirmation access, no Kaggle notebook/execution or submission, and no automatic promotion. Architect review and separate Owner authorization are required.

## 12. Evidence paths

Authoritative config: `configs/m21_2_explicit_complementarity.json`; reports under `reports/m21_2_*.json`, `reports/m21_2_candidate_comparison.csv`, `reports/M21_2_explicit_complementarity_survival_ranking.md`; M21.1a reports `reports/M21_1a_scientific_evidence_erratum.md` and `reports/m21_1a_*`; code `src/novartis_pfs/m21_1a/`, `src/novartis_pfs/m21_2/`; runner `scripts/run_m21_2_campaign.py`; private checkpoints only ignored `artifacts/m21_2/`.

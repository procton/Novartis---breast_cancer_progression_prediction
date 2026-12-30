# M31B Independent Study-Specialized and Multi-Family Ensembles

Date: 2026-12-30 | Milestone: M31B | Starting checkpoint: `bc58c5ddf81552f7700eb711b0caa63cd109ba7c`

Status token: `M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED`

Aggregate-only registry development evidence on the frozen 974-patient / 15-outer-fold partition (5 folds x seeds 2027/2028/2029); 459 censored / 515 events. The confirmation partition and hidden test outcomes were not accessed. No official combined or trial score is claimed; no trial outcomes exist locally.

## 1. Scope, authorization compliance and novelty

This milestone evaluated Architecture B (study-specialized registry-rich R and trial-portable T branches) and Architecture C (independent K05/K06-free multi-family challenger, continuous vs matched step normalization). R1/R2/T1/T2 were each evaluated independently on all 15 real registry folds. Genuine routing benefit cannot be measured locally because only registry STUDYTPE=2 outcomes exist; routing was verified only with synthetic fail-closed fixtures and `STUDYTYPE` is absent from every feature matrix, model, preprocessor and normalizer.

- Components implemented: 43 unique component states; 30 in the main CPU environment (XGBoost AFT/Cox, NumPy Efron Ridge Cox, projected pairwise linear ranking) and 13 in the unchanged isolated m8a scikit-learn worker (ExtraTrees martingale, HistGB RMST and SVR RMST across three horizons).
- Architecture B: R1/R2 each combine 4 families at equal 0.25 family weights (R-A compact AFT + Cox+toxicity; R-B extended Ridge + projected pairwise; R-C ExtraTrees martingale; R-D six RMST models), with within-family equal weights. T1/T2 combine 3 families at equal 1/3 family weights (T-A compact AFT + Cox+toxicity; T-B portable Ridge + projected pairwise; T-C six RMST models), each portable representation <=90 raw columns.
- Architecture C1 uses R1/R2/R1 component states plus a new projected pairwise P3-neutral component in four equal-0.25 families: C-A neutral AFT + treatment AFT + neutral Cox+tox, C-B extended Ridge + projected pairwise P3 neutral, C-C ExtraTrees extended martingale, C-D six RMST models. C2, R1_STEP and T1_STEP reuse identical component states/references with step ECDF only.
- Novelty limitation: model classes, preprocessing, RMST targets and feature sources are accepted methodological building blocks. The new elements are the study-specialized architecture, the independent K05/K06-free multi-family challenger and the continuous versus step training-reference normalization comparison under frozen validation. No K05/K06 fitted component or family weight is copied into C1/C2.
- No notebook generation, no K07, no Kaggle execution, no submission, no full 1,146 refit, no production routing, no new dependencies, CPU-only, no patient identifiers or predictions in committed reports.

## 2. Locked feature representations and temporal/P3 safeguards

| Representation | Columns | Blocks |
|---|---:|---|
| COMPACT_NEUTRAL | 26 | clinical_baseline:19, ecog:7 |
| COMPACT_TREATMENT | 30 | clinical_baseline:23, ecog:7 |
| COMPACT_NEUTRAL_TOX | 34 | clinical_baseline:19, ecog:7, toxicity:8 |
| COMPACT_TREATMENT_TOX | 38 | clinical_baseline:23, ecog:7, toxicity:8 |
| TRANSFER_NEUTRAL | 141 | clinical_baseline:19, clinical_enhancements:3, ecg:14, ecog:7, prior_med:18, prior_rad:16, prior_sur:6, qs1:15, qs2:10, vitals:33 |
| TRANSFER_TREATMENT | 146 | clinical_baseline:23, clinical_enhancements:4, ecg:14, ecog:7, prior_med:18, prior_rad:16, prior_sur:6, qs1:15, qs2:10, vitals:33 |
| PUBLIC_SAFE_NEUTRAL | 44 | public_safe:44 |
| PUBLIC_SAFE_TREATMENT | 48 | public_safe:48 |
| TRAJECTORY | 79 | ecg:14, ecog:7, qs1:15, qs2:10, vitals:33 |
| TOXICITY_BURDEN | 8 | toxicity:8 |
| FIXED_INTERACTIONS | 12 | interactions:12 |
| PORTABLE_NEUTRAL | 85 | clinical_baseline:19, clinical_enhancements:3, ecg:6, ecog:7, prior_med:6, prior_rad:3, prior_sur:3, qs1:6, qs2:6, toxicity:8, vitals:18 |
| PORTABLE_TREATMENT | 90 | clinical_baseline:23, clinical_enhancements:4, ecg:6, ecog:7, prior_med:6, prior_rad:3, prior_sur:3, qs1:6, qs2:6, toxicity:8, vitals:18 |
| EXTENDED_NEUTRAL | 205 | clinical_baseline:19, clinical_enhancements:3, ecg:14, ecog:7, interactions:12, prior_med:18, prior_rad:16, prior_sur:6, public_safe:44, qs1:15, qs2:10, toxicity:8, vitals:33 |
| EXTENDED_TREATMENT | 214 | clinical_baseline:23, clinical_enhancements:4, ecg:14, ecog:7, interactions:12, prior_med:18, prior_rad:16, prior_sur:6, public_safe:48, qs1:15, qs2:10, toxicity:8, vitals:33 |

Toxicity burden uses 8 documented M22 CTC/SAE total/log1p/positive/ge2 features computed deterministically from raw main fields without masked identity inference. Portable extras are 51 predeclared P3 clinical/vital/ECG/QoL/prior-history columns. Twelve fixed interactions are predeclared and P3-safe. TRAJECTORY (79 columns) is a strict subset of transfer columns and is not duplicated in EXTENDED sets. Treatment-aware views add documented therapy indicators; neutral views exclude `therapy_class_*` and therapy-family categorical fields. No acquisition-frequency predictor is included in primary representations and no validation/test quantiles are fit.

## 3. Reference verification (no refit)

| Reference | Reconstructed clean C-index | Expected | Abs diff |
|---|---:|---:|---:|
| REF_K05_P3 | 0.652184005916 | 0.652184005916 | 0.000e+00 |
| REF_K06 | 0.653702324367 | 0.653702324367 | 0.000e+00 |

All 15 reference fold checkpoints and all 45 states per reference verified by checksum, identity and split hashes; max fold-score abs diff vs accepted M30 report 0.000e+00; max scenario-primary abs diff 0.000e+00; status PASS.

## 4. Main registry clean CV results (all 10 panel rows)

| Row | Candidate | Clean C | Delta vs REF_K06 | Delta vs REF_K05_P3 | Mean transfer proxy | Route A | Route B | Route C |
|---:|---|---:|---:|---:|---:|---|---|---|
| 1 | REF_K05_P3 | 0.652184005916 | -0.001518318451 | +0.000000000000 | 0.648423570046 | REFERENCE | REFERENCE | REFERENCE |
| 2 | REF_K06 | 0.653702324367 | +0.000000000000 | +0.001518318451 | 0.649726871383 | REFERENCE | REFERENCE | REFERENCE |
| 3 | R1_REGISTRY_RICH_NEUTRAL | 0.647519784339 | -0.006182540028 | -0.004664221577 | 0.645054724915 | False | False | False |
| 4 | R2_REGISTRY_RICH_TREATMENT | 0.645929568251 | -0.007772756116 | -0.006254437665 | 0.643647078027 | False | False | False |
| 5 | T1_TRIAL_PORTABLE_NEUTRAL | 0.646924882067 | -0.006777442300 | -0.005259123850 | 0.644213814617 | False | False | False |
| 6 | T2_TRIAL_PORTABLE_TREATMENT | 0.644533707670 | -0.009168616697 | -0.007650298246 | 0.641292391739 | False | False | False |
| 7 | C1_INDEPENDENT_CONTINUOUS | 0.647613138555 | -0.006089185812 | -0.004570867361 | 0.645319955859 | False | False | False |
| 8 | C2_INDEPENDENT_STEP | 0.647602745907 | -0.006099578460 | -0.004581260009 | 0.645337164574 | False | False | NOT_ELIGIBLE |
| 9 | R1_REGISTRY_RICH_STEP | 0.647555208214 | -0.006147116153 | -0.004628797703 | 0.645051690227 | False | False | NOT_ELIGIBLE |
| 10 | T1_TRIAL_PORTABLE_STEP | 0.646946125404 | -0.006756198963 | -0.005237880512 | 0.644209698962 | False | False | NOT_ELIGIBLE |

Reference verification and numerical oracle confirm these values. Full fold-level scores, repeat means and repeats are in `reports/m31b_cv_results.json`.

## 5. Paired comparisons and bootstrap (B=2000, seed=3201)

Paired patient-level stratified fixed-OOF bootstrap used common weights across all rows, folds, repeats and scenarios; scenario-specific observed arrays were used; intervals are descriptive and exclude refit/selection/transport uncertainty and are not posterior probabilities.

| Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Pos repeats | Fold W/L/T | Mean transfer delta | Transfer 95% CI | Disagreement | Spearman |
|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|
| R1_REGISTRY_RICH_NEUTRAL | REF_K05_P3 | -0.004664221577 | -0.012391175591 | +0.003298077496 | 0/3 | 5/10/0 | -0.003368845131 | [-0.009994658796, +0.003138865549] | 0.085607 | 0.953948 |
| R1_REGISTRY_RICH_NEUTRAL | REF_K06 | -0.006182540028 | -0.013200173736 | +0.001052440960 | 0/3 | 4/11/0 | -0.004672146467 | [-0.010637143541, +0.001296657625] | 0.082322 | 0.958854 |
| R2_REGISTRY_RICH_TREATMENT | REF_K05_P3 | -0.006254437665 | -0.013507919947 | +0.001280315640 | 0/3 | 3/12/0 | -0.004776492019 | [-0.010721646747, +0.001289815702] | 0.081477 | 0.958521 |
| R2_REGISTRY_RICH_TREATMENT | REF_K06 | -0.007772756116 | -0.015137636103 | -0.000078043375 | 0/3 | 4/11/0 | -0.006079793356 | [-0.012273819622, +0.000074986244] | 0.086888 | 0.954152 |
| T1_TRIAL_PORTABLE_NEUTRAL | REF_K05_P3 | -0.005259123850 | -0.013027823256 | +0.002131976486 | 0/3 | 3/12/0 | -0.004209755429 | [-0.010839815481, +0.002339469784] | 0.084992 | 0.954059 |
| T1_TRIAL_PORTABLE_NEUTRAL | REF_K06 | -0.006777442300 | -0.014157410816 | -0.000222284634 | 0/3 | 3/12/0 | -0.005513056766 | [-0.011807513839, +0.000242091187] | 0.080300 | 0.959917 |
| T2_TRIAL_PORTABLE_TREATMENT | REF_K05_P3 | -0.007650298246 | -0.014406486520 | -0.001094788616 | 0/3 | 1/14/0 | -0.007131178307 | [-0.013061654641, -0.001625992006] | 0.078840 | 0.960949 |
| T2_TRIAL_PORTABLE_TREATMENT | REF_K06 | -0.009168616697 | -0.016505994660 | -0.002385644479 | 0/3 | 3/12/0 | -0.008434479643 | [-0.015086624409, -0.002305312265] | 0.086582 | 0.953829 |
| C1_INDEPENDENT_CONTINUOUS | REF_K05_P3 | -0.004570867361 | -0.012172464636 | +0.002991568554 | 0/3 | 5/9/1 | -0.003103614187 | [-0.009413376164, +0.003082008297] | 0.081395 | 0.958006 |
| C1_INDEPENDENT_CONTINUOUS | REF_K06 | -0.006089185812 | -0.013087050361 | +0.001162482019 | 0/3 | 4/11/0 | -0.004406915524 | [-0.010078998052, +0.001224784492] | 0.079494 | 0.961142 |
| C2_INDEPENDENT_STEP | REF_K05_P3 | -0.004581260009 | -0.012175300691 | +0.003002549257 | 0/3 | 5/10/0 | -0.003086405472 | [-0.009378624259, +0.003096624754] | 0.081385 | 0.958014 |
| C2_INDEPENDENT_STEP | REF_K06 | -0.006099578460 | -0.013092954868 | +0.001182319750 | 0/3 | 4/11/0 | -0.004389706809 | [-0.010062200043, +0.001253043147] | 0.079494 | 0.961154 |
| R1_REGISTRY_RICH_STEP | REF_K05_P3 | -0.004628797703 | -0.012362643344 | +0.003383609407 | 0/3 | 5/10/0 | -0.003371879820 | [-0.009988821385, +0.003121667473] | 0.085564 | 0.953951 |
| R1_REGISTRY_RICH_STEP | REF_K06 | -0.006147116153 | -0.013177870640 | +0.001104057172 | 0/3 | 4/11/0 | -0.004675181156 | [-0.010631870410, +0.001286941759] | 0.082300 | 0.958852 |
| T1_TRIAL_PORTABLE_STEP | REF_K05_P3 | -0.005237880512 | -0.012963218101 | +0.002178373800 | 0/3 | 3/12/0 | -0.004213871084 | [-0.010836294368, +0.002349107672] | 0.085030 | 0.954068 |
| T1_TRIAL_PORTABLE_STEP | REF_K06 | -0.006756198963 | -0.014168806845 | -0.000255944947 | 0/3 | 3/12/0 | -0.005517172421 | [-0.011820108475, +0.000256342087] | 0.080349 | 0.959928 |

### Matched comparisons

| Matched ID | Candidate | Comparator | Clean delta | 95% CI low | 95% CI high | Spearman | Pair disagreement | Net equivalent pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| treatment_aware_vs_neutral_registry_rich | R2_REGISTRY_RICH_TREATMENT | R1_REGISTRY_RICH_NEUTRAL | -0.001590216087 | -0.003796859067 | +0.000541747006 | 0.995745 | 0.022492 | -294.0 |
| treatment_aware_vs_neutral_portable | T2_TRIAL_PORTABLE_TREATMENT | T1_TRIAL_PORTABLE_NEUTRAL | -0.002391174397 | -0.006031042998 | +0.001146105827 | 0.990063 | 0.034233 | -445.0 |
| continuous_vs_step_independent | C1_INDEPENDENT_CONTINUOUS | C2_INDEPENDENT_STEP | +0.000010392648 | -0.000102300661 | +0.000111443206 | 0.999994 | 0.000202 | 2.0 |
| continuous_vs_step_R1 | R1_REGISTRY_RICH_NEUTRAL | R1_REGISTRY_RICH_STEP | -0.000035423875 | -0.000134189309 | +0.000055775720 | 0.999994 | 0.000158 | -6.5 |
| continuous_vs_step_T1 | T1_TRIAL_PORTABLE_NEUTRAL | T1_TRIAL_PORTABLE_STEP | -0.000021243337 | -0.000136451697 | +0.000088037388 | 0.999994 | 0.000223 | -4.0 |
| registry_rich_vs_portable_neutral | R1_REGISTRY_RICH_NEUTRAL | T1_TRIAL_PORTABLE_NEUTRAL | +0.000594902272 | -0.005702257659 | +0.007600132857 | 0.965654 | 0.076285 | 115.0 |
| registry_rich_vs_portable_treatment_aware | R2_REGISTRY_RICH_TREATMENT | T2_TRIAL_PORTABLE_TREATMENT | +0.001395860581 | -0.004882592171 | +0.007964440152 | 0.966506 | 0.075070 | 266.0 |
| independent_challenger_vs_REF_K06 | C1_INDEPENDENT_CONTINUOUS | REF_K06 | -0.006089185812 | -0.013087050361 | +0.001162482019 | 0.961142 | 0.079494 | -1118.0 |

## 6. Robustness across all 44 stress states / 45 total states

| Row | Clean C | Transfer-proxy mean | Transfer-proxy worst | Worst frozen delta vs REF_K06 | Mean schedule delta vs REF_K06 | Positive scenarios vs REF_K06 (44) |
|---|---:|---:|---:|---:|---:|---:|
| REF_K05_P3 | 0.652184005916 | 0.648423570046 | 0.645394538535 | -0.001795464077 | -0.001333350958 | 3 |
| REF_K06 | 0.653702324367 | 0.649726871383 | 0.647190002612 | +0.000000000000 | +0.000000000000 | 44 |
| R1_REGISTRY_RICH_NEUTRAL | 0.647519784339 | 0.645054724915 | 0.638416862755 | -0.010229039000 | -0.004742748771 | 0 |
| R2_REGISTRY_RICH_TREATMENT | 0.645929568251 | 0.643647078027 | 0.638211709155 | -0.010434192601 | -0.006472284509 | 0 |
| T1_TRIAL_PORTABLE_NEUTRAL | 0.646924882067 | 0.644213814617 | 0.638931039008 | -0.009714862748 | -0.005080631697 | 0 |
| T2_TRIAL_PORTABLE_TREATMENT | 0.644533707670 | 0.641292391739 | 0.637465219471 | -0.011180682285 | -0.007542028874 | 0 |
| C1_INDEPENDENT_CONTINUOUS | 0.647613138555 | 0.645319955859 | 0.638340764181 | -0.010305137575 | -0.004728285257 | 0 |
| C2_INDEPENDENT_STEP | 0.647602745907 | 0.645337164574 | 0.638383940617 | -0.010261961139 | -0.004724295132 | 0 |
| R1_REGISTRY_RICH_STEP | 0.647555208214 | 0.645051690227 | 0.638445973984 | -0.010199927772 | -0.004744250461 | 0 |
| T1_TRIAL_PORTABLE_STEP | 0.646946125404 | 0.644209698962 | 0.638939709889 | -0.009706191866 | -0.005069236801 | 0 |

All 45 states were evaluated with the frozen scenario frames and fail-closed M29.1 scenario dispatch inherited from accepted context; no stress-specific tuning occurred. Registry stress proxies are not trial outcomes.

## 7. Transfer-proxy, pseudo-domain and complementarity findings

| Row | Mean transfer proxy | Worst transfer proxy | Delta vs REF_K06 | Repeat positive count | Mean eligible pseudo-domain C | Mean eligible domain delta vs REF_K06 |
|---|---:|---:|---:|---:|---:|---:|
| REF_K05_P3 | 0.648423570046 | 0.645394538535 | -0.001303301337 | 0 | 0.645700094223 | -0.001615013341 |
| REF_K06 | 0.649726871383 | 0.647190002612 | +0.000000000000 | 3 | 0.647315107563 | +0.000000000000 |
| R1_REGISTRY_RICH_NEUTRAL | 0.645054724915 | 0.638416862755 | -0.004672146467 | 0 | 0.641664038116 | -0.005651069447 |
| R2_REGISTRY_RICH_TREATMENT | 0.643647078027 | 0.638211709155 | -0.006079793356 | 0 | 0.639796892547 | -0.007518215016 |
| T1_TRIAL_PORTABLE_NEUTRAL | 0.644213814617 | 0.638931039008 | -0.005513056766 | 0 | 0.640374602228 | -0.006940505335 |
| T2_TRIAL_PORTABLE_TREATMENT | 0.641292391739 | 0.637465219471 | -0.008434479643 | 0 | 0.637965707774 | -0.009349399789 |
| C1_INDEPENDENT_CONTINUOUS | 0.645319955859 | 0.638340764181 | -0.004406915524 | 0 | 0.642021725415 | -0.005293382148 |
| C2_INDEPENDENT_STEP | 0.645337164574 | 0.638383940617 | -0.004389706809 | 0 | 0.642001464914 | -0.005313642649 |
| R1_REGISTRY_RICH_STEP | 0.645051690227 | 0.638445973984 | -0.004675181156 | 0 | 0.641697306568 | -0.005617800996 |
| T1_TRIAL_PORTABLE_STEP | 0.644209698962 | 0.638939709889 | -0.005517172421 | 0 | 0.640356005120 | -0.006959102444 |

Complementarity/diversity diagnostics are descriptive only: see `reports/m31b_complementarity.json` for full 10x10 within-fold Spearman, comparable-pair disagreement, high-risk quartile overlap and net equivalent pair matrices. No new ensemble was selected from these diagnostics.

## 8. Component, family and leave-one-family-out diagnostics

Family and leave-one-family-out clean scores are descriptive per-fold mean C-indices reported in `reports/m31b_family_diagnostics.json`. Component-level clean scores are reported for continuous and step normalization across all 43 components. These diagnostics were not used to alter locked weights or select new candidates.

## 9. Treatment-aware ablation (descriptive, non-causal)

| Comparison | Clean delta | 95% CI low | 95% CI high | Positive repeats | Fold W/L/T | Transfer mean delta (8) | Spearman | Pair disagreement |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| R2_vs_R1 | -0.001590216087 | -0.003796859067 | +0.000541747006 | 0/3 | 4/11/0 | -0.001407646889 | 0.995745 | 0.022492 |
| T2_vs_T1 | -0.002391174397 | -0.006031042998 | +0.001146105827 | 0/3 | 4/11/0 | -0.002921422877 | 0.990063 | 0.034233 |

These are matched registry answers to whether documented treatment features add ranking signal under stressed documentation. They are not randomized treatment effects or trial transport evidence.

## 10. Continuous vs matched step normalization diagnostics

- Synthetic invariant checks: PASS = True; checks include knot uniqueness/order, midrank grouping of ties, monotone piecewise-linear interpolation between knots, deterministic endpoint clamps, constant-reference 0.5, row-order invariance, batch-composition invariance, non-finite rejection.
- Components verified with identical continuous and step sorted reference arrays on all 15 folds: True; all knot ordering checks passed: True; panel candidate outputs finite in [0,1]: True.
- Per-component tie fractions, unique knot counts, reference hashes and continuous-vs-step clean score differences are in `reports/m31b_normalization_diagnostics.json`.

## 11. Inner cross-fit integrity and study routing

- Inner cross-fit integrity: status PASS; 43 components x 15 folds, 3 inner folds each, one-to-one coverage of outer-training patients, training-only preprocessing, no confirmation overlap.
- Synthetic routing verification: status PASS; fixtures passed True, invalid/missing/unknown fail-closed True, no input mutation True, locality True.

## 12. Portability assessment

| Row | Clean C | Mean transfer proxy | Worst transfer proxy | Transfer mean delta vs K06 | Qualifies Route A/B/C |
|---|---:|---:|---:|---:|---|
| T1_TRIAL_PORTABLE_NEUTRAL | 0.646924882067 | 0.644213814617 | 0.638931039008 | -0.005513056766 | False/False/False |
| T2_TRIAL_PORTABLE_TREATMENT | 0.644533707670 | 0.641292391739 | 0.637465219471 | -0.008434479643 | False/False/False |
| REF_K06 | 0.653702324367 | 0.649726871383 | 0.647190002612 | +0.000000000000 | False/False/False |
| REF_K05_P3 | 0.652184005916 | 0.648423570046 | 0.645394538535 | -0.001303301337 | False/False/False |

Any T1/T2 advantage is limited to registry stress/documentation-shift proxies and does not demonstrate trial truth-set performance. T1/T2 remain exploratory portability candidates for possible future Architect review only if separately authorized.

## 13. Qualification decision and deterministic recommendations

- Final status token: `M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED` (predeclared status precedence applied after routes; integrity failures present: False).
- Route A qualifiers: []
- Route B qualifiers: []
- Route C qualifiers: []
- A_best_registry_candidate: `NO_CANDIDATE_QUALIFIES_ROUTE_A`
- B_most_plausible_portable_candidate: `NO_CANDIDATE_QUALIFIES_ROUTE_B`
- C_strongest_independent_challenger: `NO_INDEPENDENT_CHALLENGER_QUALIFIES`
- D_future_study_specialized_release_review: `NO`
- E_future_unified_independent_release_review: `NO`
- ranking_rules_locked_before_outcomes: `True`

Route thresholds were locked in config before results: Route A clean delta vs REF_K06 >= +0.002, >=2/3 positive repeats, >=9/15 nonnegative folds, mean transfer proxy delta >= -0.001, worst frozen delta >= -0.003, mean schedule delta >= -0.002. Route B (portability) clean delta >= -0.002, mean transfer proxy delta >= +0.0025, >=2/3 positive transfer repeats, worst frozen delta >= 0.0, mean schedule delta >= -0.001. Route C (experimental submission review only for R1/R2/T1/T2/C1; controls ineligible) clean delta >= -0.0015, >=2/3 clean repeats >= -0.002, mean transfer delta >= -0.0005, worst frozen delta >= -0.003, mean schedule delta >= -0.002, pair disagreement vs K06 >= 5%, mean within-fold Spearman <= 0.98, no unresolved integrity/temporal/numerical/dependency blocker. Route C is not proof of non-inferiority or expected leaderboard gain; thresholds are descriptive exploratory criteria, not significance tests.

## 14. Verification, protected evidence and runtime

- Independent numerical verification: PASS; 6750 fold-score cells checked with max abs diff 0.000e+00; 66 bootstrap intervals recomputed independently with max abs field diff 0.000e+00
- Protected evidence: PASS; raw CSVs present 19; M9.4B hash-only verified 4/4; third-party notebooks unchanged True; root submission.csv absent True; privacy scan clean True.
- Runtime: campaign wall 1196.0 s (budget 7200 s); main peak RSS 1.433 GiB; worker max peak RSS 1.353 GiB; target 2.0 GiB, hard 10.0 GiB; CPU-only; no torch/tensorflow/xgboost in worker; no dependency installation.

## 15. Limitations and strongest counterevidence

- All estimates are registry development evidence under repeated folds; folds are dependent and bootstrap intervals are descriptive, not posterior probabilities.
- Trial outcomes are unavailable, so no trial C-index or official combined score exists. A positive registry transfer-proxy result cannot establish trial performance.
- Retained stress scenarios are registry/documentation proxies; strong stress stability is not external validation.
- Treatment features are observational indicators, not causal therapies; matching by view cannot remove confounding.
- Any candidate failing thresholds is honestly reported as negative; no threshold was weakened after results.
- Strongest counterevidence is any negative clean/transfer/frozen/schedule delta or failing fold/repeat criterion shown above; see `reports/m31b_candidate_comparison.csv` and `reports/m31b_qualification_decision.json` for exact failure conditions by route.

## 16. Reproducibility

Locked config: `configs/m31b_independent_study_ensembles.json` SHA-256 `342f20f46b003e0cc40b97f2b0a22cc2ae4e78fc1a0212c800dd232deb4f3187`; experiment fingerprint `6f2c8d56c31496291922b9b35d1a79c75689be05a066c9470e3d895d4f6fcab9`; implementation combined SHA-256 `289cdf1b0ce1e0b13eac787f25c607c922be1704ca542b84f7520a3c8667371b`. Re-run with `python scripts/run_m31b_campaign.py` (resumable checksum-validated fold checkpoints under ignored `artifacts/m31b/`). All committed reports are aggregate-only with no patient identifiers or patient-level predictions.

# M30.1 — Bootstrap Reporting Correction and Cross-Report Numerical Consistency

**Final correction status:** `M30_1_CORRECTED_DECISION_UNCHANGED` · Date 2026-12-30

- Starting checkpoint: `23cf0edda8f791a39c4428f4ad7b99473dd4b6b7`
- Config file SHA-256: `245b5cce537bb20918aea4882f7d4d92700da0acb84e4bd65f6d1a9fcebb750d` · Implementation combined SHA-256: `e3bba791b56f085553d250f456b844388e4b29c69e07f96b962d757c61637144`
- Scope: correction and independent verification of the confirmed M30 bootstrap observed-statistic defect using checksum-verified M30 checkpoints; no retraining, no new model, no threshold/weight/feature/fold changes, no confirmation/hidden-test access, no external data/models, GPU, notebook or submission. Historical M30 reports preserved byte-identically.

## 1. Confirmed defect and root cause

- **Root cause:** `scenario_primary comprehension called _primary(fold_scores[rid], ...) without selecting fold_scores for the scenario id, and _obs_map(row, scenario) ignored its scenario argument; bootstrap replicate columns already used scenario-specific panel_arrays, so only observed transfer-proxy statistics were wrong.`
- **Affected records:** `32` of expected `32` = {'transfer_proxy_mean_absolute_observed': 12, 'transfer_proxy_mean_delta_vs_REF_K05_P3_observed': 10, 'transfer_proxy_mean_delta_vs_REF_K06_observed': 10}.
- Bootstrap distribution/CI/frequency fields unchanged from M30: `True` (max abs diff `0.000e+00`); only the observed point statistic was defective because replicate columns already used scenario-specific prediction arrays.
- Example `ENS_K06_RMST_COMPACT` transfer mean Δ vs REF_K06: M30 reported `-0.0006093179980587`; corrected `+0.0004827891503504` (abs diff `1.092e-03`).
- Example `ENS_K06_RMST_PUBLIC` transfer mean Δ vs REF_K06: M30 reported `-0.0006780071278220`; corrected `+0.0001663050607963` (abs diff `8.443e-04`).

## 2. Corrected 15-fold clean and transfer comparison

| Candidate | Role | Clean C | Clean Δ vs REF_K06 | Clean Δ vs REF_K05_P3 | Repeat+ | Nonneg | Mean transfer | Transfer Δ vs REF_K06 | Worst frozen Δ | Schedule Δ | Route A | Route B | Route C |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `REF_K05_P3` | reference | 0.652184005916 | -0.001518318451 | +0.000000000000 | 0 | 7 | 0.648423570046 | +0.000000000000 | +0.000000000000 | +0.000000000000 | REFER | REFER | NOT_ELIGIBLE |
| `REF_K06` | primary_reference | 0.653702324367 | +0.000000000000 | +0.001518318451 | 0 | 15 | 0.649726871383 | +0.000000000000 | +0.000000000000 | +0.000000000000 | REFER | REFER | NOT_ELIGIBLE |
| `RMST12_COMPACT` | standalone_candidate | 0.640234467087 | -0.013467857280 | -0.011949538830 | 0 | 1 | 0.638915665802 | -0.010811205581 | -0.012058256379 | -0.013004299796 | False | False | NOT_ELIGIBLE |
| `RMST12_TRANSFER` | standalone_candidate | 0.626680582739 | -0.027021741628 | -0.025503423178 | 0 | 1 | 0.625567819242 | -0.024159052141 | -0.036619830511 | -0.024065629256 | False | False | NOT_ELIGIBLE |
| `RMST12_PUBLIC_SAFE` | standalone_candidate | 0.632498234239 | -0.021204090128 | -0.019685771677 | 0 | 4 | 0.631772290071 | -0.017954581312 | -0.022545432677 | -0.019328240069 | False | False | NOT_ELIGIBLE |
| `RMST12_PUBLIC_SAFE_PROBIT` | aggregation_diagnostic | 0.633745362195 | -0.019956962172 | -0.018438643722 | 0 | 4 | 0.632282747905 | -0.017444123477 | -0.020945500942 | -0.018890839152 | False | False | NOT_ELIGIBLE |
| `ENS_K05_RMST_COMPACT` | fixed_complementary_ensemble | 0.652140118239 | -0.001562206128 | -0.000043887677 | 1 | 6 | 0.649206708418 | -0.000520162965 | -0.000573963168 | -0.001163589581 | False | False | False |
| `ENS_K05_RMST_TRANSFER` | fixed_complementary_ensemble | 0.649741206685 | -0.003961117682 | -0.002442799231 | 0 | 4 | 0.646661559300 | -0.003065312083 | -0.003258976414 | -0.003260379566 | False | False | False |
| `ENS_K05_RMST_PUBLIC` | fixed_complementary_ensemble | 0.651878820594 | -0.001823503773 | -0.000305185322 | 0 | 5 | 0.648695829317 | -0.001031042066 | -0.001019088172 | -0.001221850820 | False | False | False |
| `ENS_K06_RMST_COMPACT` | fixed_complementary_ensemble | 0.653093006369 | -0.000609317998 | +0.000909000453 | 1 | 6 | 0.650209660533 | +0.000482789150 | +0.000530882658 | -0.000235572459 | False | False | False |
| `ENS_K06_RMST_TRANSFER` | fixed_complementary_ensemble | 0.651263957555 | -0.002438366812 | -0.000920048361 | 0 | 4 | 0.648054892229 | -0.001671979154 | -0.001954163563 | -0.001857224028 | False | False | False |
| `ENS_K06_RMST_PUBLIC` | fixed_complementary_ensemble | 0.653024317239 | -0.000678007128 | +0.000840311323 | 1 | 7 | 0.649893176444 | +0.000166305061 | +0.000612648440 | -0.000002642614 | False | False | False |

| Candidate | Comparator | Clean Δ | Clean 95% CI | Transfer mean Δ | Transfer 95% CI | Spearman | Pair disagreement | Net eq |
|---|---|---:|---|---:|---|---:|---:|---:|
| `RMST12_COMPACT` | `REF_K05_P3` | -0.011949538830 | [-0.024347799410, -0.000358062885] | -0.009507904244 | [-0.020889812741, +0.001331022754] | 0.872971 | 0.150646 | -2207.5 |
| `RMST12_COMPACT` | `REF_K06` | -0.013467857280 | [-0.026462449418, -0.001206382900] | -0.010811205581 | [-0.023029683176, +0.000519961828] | 0.862381 | 0.156808 | -2488.5 |
| `RMST12_TRANSFER` | `REF_K05_P3` | -0.025503423178 | [-0.038076368244, -0.012452524970] | -0.022855750804 | [-0.034249530675, -0.011063975691] | 0.842527 | 0.163347 | -4684.5 |
| `RMST12_TRANSFER` | `REF_K06` | -0.027021741628 | [-0.040299166195, -0.013417052587] | -0.024159052141 | [-0.036063395719, -0.012356317144] | 0.838388 | 0.167215 | -4965.5 |
| `RMST12_PUBLIC_SAFE` | `REF_K05_P3` | -0.019685771677 | [-0.033266167664, -0.005822233301] | -0.016651279975 | [-0.028263766704, -0.004166925908] | 0.824656 | 0.178880 | -3617.5 |
| `RMST12_PUBLIC_SAFE` | `REF_K06` | -0.021204090128 | [-0.035423675093, -0.007114615725] | -0.017954581312 | [-0.030091427626, -0.004896338119] | 0.814399 | 0.184590 | -3898.5 |
| `RMST12_PUBLIC_SAFE_PROBIT` | `REF_K05_P3` | -0.018438643722 | [-0.032060355809, -0.004673103009] | -0.016140822141 | [-0.027775083874, -0.003426165353] | 0.824103 | 0.177093 | -3389.0 |
| `RMST12_PUBLIC_SAFE_PROBIT` | `REF_K06` | -0.019956962172 | [-0.033879775319, -0.005822843334] | -0.017444123477 | [-0.029481446491, -0.004351889866] | 0.814102 | 0.182722 | -3670.0 |
| `ENS_K05_RMST_COMPACT` | `REF_K05_P3` | -0.000043887677 | [-0.003510474113, +0.003198045306] | +0.000783138372 | [-0.002181234946, +0.003663416522] | 0.990989 | 0.037284 | -7.5 |
| `ENS_K05_RMST_COMPACT` | `REF_K06` | -0.001562206128 | [-0.006219728899, +0.002860701368] | -0.000520162965 | [-0.004910785636, +0.003767611369] | 0.982133 | 0.052665 | -288.5 |
| `ENS_K05_RMST_TRANSFER` | `REF_K05_P3` | -0.002442799231 | [-0.006028488748, +0.001154178002] | -0.001762010746 | [-0.004715780311, +0.001276367708] | 0.989114 | 0.040395 | -441.0 |
| `ENS_K05_RMST_TRANSFER` | `REF_K06` | -0.003961117682 | [-0.008556890564, +0.000492186960] | -0.003065312083 | [-0.007318173208, +0.000857793107] | 0.981798 | 0.053728 | -722.0 |
| `ENS_K05_RMST_PUBLIC` | `REF_K05_P3` | -0.000305185322 | [-0.004054932608, +0.003662733884] | +0.000272259271 | [-0.002773640430, +0.003636566042] | 0.987841 | 0.043931 | -52.0 |
| `ENS_K05_RMST_PUBLIC` | `REF_K06` | -0.001823503773 | [-0.006676199397, +0.002978073813] | -0.001031042066 | [-0.005599405329, +0.003387650165] | 0.978887 | 0.057929 | -333.0 |
| `ENS_K06_RMST_COMPACT` | `REF_K05_P3` | +0.000909000453 | [-0.002866454330, +0.004522369283] | +0.001786090487 | [-0.001587082601, +0.005028062205] | 0.987099 | 0.044487 | +169.5 |
| `ENS_K06_RMST_COMPACT` | `REF_K06` | -0.000609317998 | [-0.004136560108, +0.002659044623] | +0.000482789150 | [-0.002634141141, +0.003376116398] | 0.990438 | 0.038951 | -111.5 |
| `ENS_K06_RMST_TRANSFER` | `REF_K05_P3` | -0.000920048361 | [-0.005100437078, +0.003219841684] | -0.000368677817 | [-0.004014483208, +0.003317683247] | 0.983889 | 0.048977 | -165.0 |
| `ENS_K06_RMST_TRANSFER` | `REF_K06` | -0.002438366812 | [-0.006030539587, +0.001373236042] | -0.001671979154 | [-0.004760127083, +0.001374694159] | 0.988991 | 0.041409 | -446.0 |
| `ENS_K06_RMST_PUBLIC` | `REF_K05_P3` | +0.000840311323 | [-0.003331493774, +0.005328657371] | +0.001469606398 | [-0.002077779268, +0.005155677384] | 0.983977 | 0.050497 | +159.5 |
| `ENS_K06_RMST_PUBLIC` | `REF_K06` | -0.000678007128 | [-0.004513540757, +0.003202358292] | +0.000166305061 | [-0.003032589598, +0.003512205127] | 0.987447 | 0.045168 | -121.5 |

- Paired bootstrap B=2000, seed=3201, valid `2000/2000`; common patient weights and scenario-specific predictions verified; frequencies are descriptive, not posterior probabilities.

## 3. Independent oracle and mutation-style verification

- Oracle status `PASS`, failed checks `[]`; 8 checks.
  - `all_45x12_scenario_primaries_match_independent_fold_concordance_and_m30_report`: **PASS** — {"max_abs_diff": 0.0, "mismatch_count": 0}
  - `independent_bootstrap_weights_match_accepted_protocol`: **PASS** — {"sorted_ids_equal": true, "weights_array_equal": true, "weights_sha256": "42b84d141a746aeec5aeb09a910baee4d068ca895c44e3f0a585d26614b9aa23"}
  - `independent_bootstrap_replicates_ci_frequencies_match_corrected_report`: **PASS** — {"field_mismatch_count": 0, "interval_count": 64, "max_abs_diff_replicate_primary_matrices": 0.0, "max_abs_diff_reported_summary_fields": 0.0, "requested_replicates": 2000, "seed": 3201, "sentinel_cases": [{"candidate": "REF_K06", "comparator": null, "comparison_type": "clean_primary_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.6538806517164879, "independent_bootstrap_sd": 0.012167772282587036, "independent_ci95": [0.6297277678778089, 0.6773165162209644], "independent_observed": 0.6537023243669238, "independent_positive_frequency": 1.0}, {"candidate": "REF_K06", "comparator": null, "comparison_type": "transfer_proxy_mean_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.6498791005308123, "independent_bootstrap_sd": 0.011975247619679294, "independent_ci95": [0.6263629327443113, 0.673060820386553], "independent_observed": 0.6497268713828581, "independent_positive_frequency": 1.0}, {"candidate": "ENS_K06_RMST_COMPACT", "comparator": null, "comparison_type": "clean_primary_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.6531892817973801, "independent_bootstrap_sd": 0.012179556642353428, "independent_ci95": [0.6290948293424921, 0.6767236565174398], "independent_observed": 0.653093006368865, "independent_positive_frequency": 1.0}, {"candidate": "ENS_K06_RMST_COMPACT", "comparator": null, "comparison_type": "transfer_proxy_mean_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.6502980827792308, "independent_bootstrap_sd": 0.012016855045509285, "independent_ci95": [0.626954008253071, 0.6737171065803503], "independent_observed": 0.6502096605332085, "independent_positive_frequency": 1.0}, {"candidate": "ENS_K06_RMST_PUBLIC", "comparator": null, "comparison_type": "clean_primary_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.653253229847865, "independent_bootstrap_sd": 0.012210584587671663, "independent_ci95": [0.6288928322920466, 0.6768812560458618], "independent_observed": 0.6530243172391018, "independent_positive_frequency": 1.0}, {"candidate": "ENS_K06_RMST_PUBLIC", "comparator": null, "comparison_type": "transfer_proxy_mean_absolute", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.6500736469975699, "independent_bootstrap_sd": 0.012073102940903241, "independent_ci95": [0.6260862043850265, 0.673857712979131], "independent_observed": 0.6498931764436544, "independent_positive_frequency": 1.0}, {"candidate": "ENS_K06_RMST_COMPACT", "comparator": "REF_K06", "comparison_type": "clean_delta_vs_REF_K06", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": -0.0006913699191079515, "independent_bootstrap_sd": 0.0017395678476205033, "independent_ci95": [-0.004136560107667042, 0.0026590446232740393], "independent_observed": -0.0006093179980587449, "independent_positive_frequency": 0.343}, {"candidate": "ENS_K06_RMST_COMPACT", "comparator": "REF_K06", "comparison_type": "transfer_proxy_mean_delta_vs_REF_K06", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.0004189822484184564, "independent_bootstrap_sd": 0.0015508452942922116, "independent_ci95": [-0.0026341411406757996, 0.003376116397826321], "independent_observed": 0.0004827891503503823, "independent_positive_frequency": 0.6075}, {"candidate": "ENS_K06_RMST_PUBLIC", "comparator": "REF_K06", "comparison_type": "clean_delta_vs_REF_K06", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": -0.0006274218686228952, "independent_bootstrap_sd": 0.001966077114607453, "independent_ci95": [-0.004513540756666828, 0.003202358291776809], "independent_observed": -0.0006780071278219557, "independent_positive_frequency": 0.371}, {"candidate": "ENS_K06_RMST_PUBLIC", "comparator": "REF_K06", "comparison_type": "transfer_proxy_mean_delta_vs_REF_K06", "corrected_abs_diff_max": 0.0, "independent_bootstrap_mean": 0.00019454646675749691, "independent_bootstrap_sd": 0.0016888906424529474, "independent_ci95": [-0.003032589598237176, 0.003512205127320924], "independent_observed": 0.00016630506079629015, "independent_positive_frequency": 0.538}], "valid_replicates": 2000}
  - `m30_bootstrap_distributions_and_cis_unchanged_by_correction`: **PASS** — {"max_abs_diff": 0.0}
  - `transfer_mean_and_clean_primary_identities`: **PASS** — {"max_abs_diff": 0.0}
  - `independent_route_decision_matches_frozen_threshold_decision`: **PASS** — {"boolean_mismatch_count": 0, "final_scientific_status": "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED", "max_abs_numeric_diff": 0.0, "qualified_any_route": [], "structure_mismatch_count": 0}
  - `corrected_decision_consistent_with_independent_decision`: **PASS** — {"corrected_status": "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED", "independent_status": "M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED"}
  - `scenario_resolution_complete_fail_closed_and_clean_substitution_detected`: **PASS** — {"changed_input_scenarios": 31, "fold_count": 15, "identical_input_legitimate_noop_scenarios": 13, "scenario_count": 45}
- Scenario integrity: 45 states × 15 folds × 12 rows; changed-input scenarios `31`, identical-input legitimate no-op scenarios `13`; no clean-frame substitution detected.

## 4. Cross-report numerical consistency and historical audit

- Reusable verifier `src/novartis_pfs/m30_1/consistency.py` status `PASS`, checks `['cv_availability_panel_set', 'cv_row_set_mismatch', 'robustness_row_set', 'decision_route_candidate_set', 'cv_fold_count_15', 'cv_repeat_aggregation', 'cv_delta_identity', 'cv_fold_wins_losses_ties_sum_15', 'cv_availability_agreement', 'scenario_mean_aggregation_declared', 'bootstrap_observed_equals_independent_scenario_statistic', 'bootstrap_intervals_match_independent_oracle', 'paired_clean_delta_identity', 'paired_fold_wlt_sum_15', 'paired_bootstrap_observed_values', 'decision_frozen_thresholds', 'decision_route_conditions_match_frozen_thresholds', 'decision_route_pass_logic', 'decision_qualified_lists_consistent', 'decision_clean_and_transfer_scenario_identities']`, failures `[]`; tolerances deterministic `1e-10`, serialized 12dp `5e-13`, serialized 6dp `5e-07`.
- Bounded static audit M27B–M30: confirmed defects `['HIST-M30-DEFECT-001']`, suspected historical issues `[]`; no historical report rewritten, no historical rerun performed.

## 5. Decision comparison and status

- M30 original decision: `M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`; M30.1 corrected decision: `M30_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`; qualified candidates any route `[]` (unchanged `True`).
- **Final correction status: `M30_1_CORRECTED_DECISION_UNCHANGED`.** Thresholds, candidates, feature representations, weights, folds and decisions preserved; no candidate promoted even if decision had changed; automatic promotion false.

## 6. Protected evidence, privacy and runtime

- Protected evidence `PASS`: raw CSVs `19/19`; M30 frozen reports byte-identical `True`; private M9.4B hash-only `4/4`; third-party unchanged `True`; root submission absent `True`; privacy scan clean `True`.
- CPU-only correction wall `165.04 s`, peak RSS `1034772` KiB (`0.987` GiB); no retraining; all reports aggregate-only/no patient identifiers.
- Stop after M30.1; no M31B execution, notebook, Kaggle execution/submission, routing or confirmation access.

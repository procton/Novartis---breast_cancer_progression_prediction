# M21.1 — Effective Regularization and Categorical Encoding Decomposition

**Principal status:** `M21_1_REGULARIZATION_MECHANISM_PROMISING`

**Starting checkpoint:** `114652cddaf28df54a8d5b2046d36a03562301e8`

**Config SHA-256:** `e9ce7aa5db030d7d75e082df95b9e81e2089999904ebdef83b5bf4b202712259`

**Experiment fingerprint:** `acdf9e86ba6ad952caffdbc5532980f17fb8572c4ef7e5d1ed3730b441064d38`

**Deployment disposition:** K03/K04.1a remain unchanged; no automatic promotion, notebook or submission

## 1. Executive summary

- Reference reconstruction: **PASS**; M21 C00 raw `0.629850836971` / normalized `0.629902710470`; M21 C01 raw `0.636053269884` (delta `+0.006202432913`); K03 clean `0.649927529242`; worst frozen `0.642222758886` (`S05d_longitudinal_absent`); worst schedule `0.645894920163` (`SCHED_EARLY_FOLLOWUP_RETAINED`).
- Mathematical/synthetic verification: **PASS**, 33 synthetic checks passed before survival; all 15-fold real equivalence and reference parity checks passed.
- Complete panel: **18 rows** (9 standalone rankers R00–R08 + 9 fixed equal-third ensembles E00–E08) evaluated on all 15 frozen development outer folds and all 30 validation-only stress scenarios.
- Final principal status: **`M21_1_REGULARIZATION_MECHANISM_PROMISING`**.

## 2. Scope, preservation and leakage controls

- CPU-only; frozen 974 development patients (515 events / 459 censored); 15 frozen outer folds (repeat seeds 2027/2028/2029 x five folds); no confirmation-partition access, hidden-test access, full-1,146 refit, external data/pretrained assets, GPU/CUDA/Torch/TensorFlow, new dependencies, notebook generation/execution or submission.
- Accepted M21 C00/C01 and K03 references were reproduced; M21 checkpoints/config/reports/code/tests, M19/M20/M19R accepted evidence, 19 raw CSVs, M3 partitions and K03/K04.1a deployment artifacts are protected by hash audit.
- All transformations, duplicate mappings, projection coefficients, SVD/QR bases, penalty mappings, rankers and ECDF references were fitted strictly on outer-training data; no validation agreement was used to construct mappings.
- M21 learned phenotype representations were not retrained; no new features, no masked identity inference, no target encoding, no M20 pair weighting, no penalty/regularization/seed/ensemble-weight search, and no threshold changes after results.
- Hash-locked `README.md`, `docs/ARCHITECTURE.md` and `docs/VALIDATION.md` remain byte-unchanged; M21.1 architecture/validation details are recorded in this versioned report and governance docs.

## 3. Reference reconstruction and accepted M21/K03 checks

| Reference quantity | Reproduced value |
|---|---:|
| M21 C00 raw standalone primary | 0.629850836971 |
| M21 C00 normalized standalone primary | 0.629902710470 |
| M21 C01 raw standalone primary | 0.636053269884 |
| M21 C01 normalized standalone primary | 0.636108483273 |
| M21 C01 raw delta vs C00 | +0.006202432913 |
| K03 / ENS_00 clean primary | 0.649927529242 |
| M21 ENS_01 primary | 0.649660839876 |
| K03 worst frozen scenario | 0.642222758886 (`S05d_longitudinal_absent`) |
| K03 mean frozen | 0.647185483631 |
| K03 worst schedule | 0.645894920163 (`SCHED_EARLY_FOLLOWUP_RETAINED`) |
| K03 mean schedule | 0.648129485001 |
| Component A normalized standalone primary | 0.642879686373 |
| Component B normalized standalone primary | 0.641142382092 |

Fold-level parity against accepted M21 checkpoints: R00_vs_M21_C00: clean max diff `0.000e+00`, all-31-scenario max diff `0.000e+00`, coefficient max diff `0.000e+00`; R01_vs_M21_C01: clean max diff `8.882e-16`, all-31-scenario max diff `1.110e-15`, coefficient max diff `0.000e+00`; E00_vs_M21_ENS_00: clean max diff `0.000e+00`, all-31-scenario max diff `0.000e+00`, coefficient max diff `0.000e+00`; E01_vs_M21_ENS_01: clean max diff `0.000e+00`, all-31-scenario max diff `0.000e+00`, coefficient max diff `0.000e+00`.

## 4. Exact redundancy, signed-duplicate and rank audit

Definitions: byte-identical = exact float64 bytes; numerically identical = max absolute column difference <= 1e-12; signed equivalence = max absolute difference <= 1e-12 after allowing a ±1 sign. The historical M21 repeated-byte counter increments once per repeated byte-identical column after the first (`sum_g (m_g-1)`); M21.1 separately reports redundant columns, equivalence-class count, unordered duplicate pairs (`sum_g m_g*(m_g-1)/2`) and maximum multiplicity. Highly correlated columns are reported descriptively and are never automatically treated as exact duplicates.

| Matrix | Columns mean [min,max] | Numerical rank mean [min,max] | Effective rank entropy mean [min,max] | Stable rank mean [min,max] | Retained condition number mean [min,max] | Byte historical repeated counter mean [min,max] | Signed redundant columns mean [min,max] | Signed unordered pairs mean [min,max] | Signed max multiplicity max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| X | 149.33 [147.00, 151.00] | 149.33 [147.00, 151.00] | 66.132 [64.884, 67.394] | 13.626 [13.228, 13.953] | 304.25 [126.55, 465.74] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 1 |
| Z | 59.00 [59.00, 59.00] | 40.00 [40.00, 40.00] | 32.568 [32.480, 32.710] | 11.549 [11.320, 11.843] | 14.22 [11.64, 22.01] | 0.00 [0.00, 0.00] | 10.00 [10.00, 10.00] | 10.00 [10.00, 10.00] | 2 |
| W | 208.33 [206.00, 210.00] | 163.20 [161.00, 165.00] | 75.515 [74.193, 76.548] | 18.203 [17.671, 18.647] | 315.68 [132.33, 481.56] | 20.87 [20.00, 21.00] | 30.87 [30.00, 31.00] | 40.87 [40.00, 41.00] | 3 |

- Rank increment `rank(W)-rank(X)` mean `13.867` across folds (range `13–14`).
- Projection rank component summary: rank(Z_parallel) mean `40.00`, rank(Z_residual) mean `13.87`, rank(Z) mean `40.00`; component ranks can overlap in the paired-column span, whereas `rank(X)+rank(Z_residual)=rank(W)` is exact.
- Cross-block signed equivalence classes across folds: mean `20.87 [20, 21]`; X-only signed classes and Z-only signed classes are distinguished in `m21_1_duplicate_equivalence_classes.json`.
- Historical M21 byte-counter parity: every fold matched M21 C00/C01 reported exact duplicate counts for X/W (`match_c00/max_c01` all true); historical repeated counter differs from unordered duplicate pairs whenever multiplicity >2 and both are reported separately.
- Near-duplicate correlation: max absolute off-diagonal corr W mean `1.000000`; W pairs >=0.999 mean `40.87`; W pairs >=0.9999 mean `40.87`.
- Validation relationship validity: clean validation violated classes across all folds: `True`; scenarios with any training-equivalent duplicate relation violation across folds: `M21_S_METASTATIC_UNKNOWN, M21_S_THERAPY_UNKNOWN`.
- Detailed per-fold classes, member feature names, ± signs, canonical representatives, byte/numerical/signed counts and R02/R03 mappings are in `m21_1_duplicate_equivalence_classes.json` and `m21_1_matrix_redundancy_audit.json`.

## 5. Projected versus residual categorical information

- Parallel Z energy fraction: mean `0.817212` (range `0.814104–0.820101`).
- Residual Z energy fraction: mean `0.182788` (range `0.179899–0.185896`).
- Orthogonality `max|X^T Z_residual|`: mean `3.873e-12`, max `6.185e-12`; decomposition reconstruction max abs error max `1.776e-15`.
- Projection B rank mean `40.00`, retained condition number mean `17.04 [8.32, 27.43]`.
- Residual energy by source categorical field is reported per fold and summarized in `m21_1_projection_diagnostics.json`; original standardized Z scale is preserved after residualization, with no whitening or restandardization.

## 6. Mathematical verification

- Status **PASS**: synthetic verification 33 checks all passed before survival; all real-fold equivalence checks passed.

| Equivalence comparison | Max training raw diff | Max all-31-scenario raw diff | Max normalized ECDF diff | Max objective abs diff | Max coefficient L2 error | Max C-index abs diff |
|---|---:|---:|---:|---:|---:|---:|
| R01_vs_R04 | 4.380e-11 | 4.137e-11 | 0.000e+00 | 2.220e-16 | 5.491e-12 | 0.000e+00 |
| R01_vs_R05 | 4.989e-11 | 3.610e-11 | 0.000e+00 | 2.220e-16 | 6.990e-12 | 0.000e+00 |
| R03_vs_direct_multiplicity_ridge | 3.703e-11 | 3.394e-11 | 0.000e+00 | 1.110e-16 | 6.706e-12 | 0.000e+00 |
| R07_vs_direct_generalized_X | 8.771e-15 | 8.049e-15 | 0.000e+00 | 1.110e-16 | 7.835e-15 | 0.000e+00 |

R04/R05 are numerical-equivalence controls for R01; R03 direct multiplicity and R07 direct generalized penalty are independently verified by preconditioned generalized-Ridge solves. Step-ECDF discontinuities can separate raw numerical differences from normalized ranking/tie summaries; both are reported separately and no tolerance was silently relaxed. Synthetic checks cover duplicate multiplicities 2/3/5, signed classes/counting conventions, query-different training-equivalent columns, projection orthogonality/zero residual, constant columns, rank cutoffs, gradients, SPD rejection, non-finite fail-closed behavior, serialization/reload, immutability and optimizer diagnostics.

## 7. Complete 18-row clean validation comparison

| Candidate | Panel | Role | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Decision |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| R00_ORIGINAL | ranker | reference | 0.629850836971 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative_reference |
| R01_CATEGORICAL_FULL | ranker | historical_reproduction | 0.636053269884 | +0.006202 | 10/15 | 3/3 | 10/5/0 | +0.007567 | +0.006344 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | historical_reproduction |
| R02_EXACT_DEDUPLICATED | ranker | research_mechanism | 0.631085821745 | +0.001235 | 9/15 | 2/3 | 9/6/0 | +0.002704 | +0.001062 | +0.001559 | +0.001308 | +0.001283 | +0.000964 | mechanism_does_not_qualify |
| R03_DUPLICATION_ONLY | ranker | research_mechanism | 0.633272876027 | +0.003422 | 9/15 | 3/3 | 9/6/0 | +0.002684 | +0.003696 | -0.003812 | +0.002201 | +0.004098 | +0.003678 | mechanism_qualifies |
| R04_RANK_COMPRESSED_EQUIVALENT | ranker | equivalence_control | 0.636053269884 | +0.006202 | 10/15 | 3/3 | 10/5/0 | +0.007567 | +0.006344 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | equivalence_control_not_scientific_candidate |
| R05_GENERALIZED_RIDGE_EQUIVALENT | ranker | equivalence_control | 0.636053269884 | +0.006202 | 10/15 | 3/3 | 10/5/0 | +0.007567 | +0.006344 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | equivalence_control_not_scientific_candidate |
| R06_RESIDUAL_CATEGORICAL | ranker | research_mechanism | 0.626718752539 | -0.003132 | 6/15 | 0/3 | 6/9/0 | -0.001829 | -0.003248 | -0.003400 | -0.003164 | -0.003090 | -0.002924 | mechanism_does_not_qualify |
| R07_PROJECTED_GEOMETRY_ONLY | ranker | research_mechanism | 0.637168646237 | +0.007318 | 13/15 | 3/3 | 13/2/0 | +0.007663 | +0.007782 | +0.000769 | +0.005953 | +0.008232 | +0.007407 | mechanism_qualifies |
| R08_CLINICAL_BLOCK_RIDGE | ranker | research_mechanism | 0.634927207686 | +0.005076 | 13/15 | 3/3 | 13/2/0 | +0.005384 | +0.005100 | +0.000206 | +0.003986 | +0.005561 | +0.005195 | mechanism_qualifies |
| E00 | ensemble | reference_unchanged_K03 | 0.649927529242 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative_reference_K03 |
| E01 | ensemble | historical_reproduction | 0.649660839876 | -0.000267 | 7/15 | 1/3 | 7/8/0 | +0.000775 | -0.000156 | -0.002060 | -0.000113 | -0.000527 | -0.000423 | historical_reproduction_E01 |
| E02 | ensemble | research_ensemble | 0.649703839704 | -0.000224 | 7/15 | 2/3 | 7/8/0 | +0.000820 | -0.000063 | -0.000402 | -0.000017 | -0.000380 | -0.000264 | ensemble_route_not_passed |
| E03 | ensemble | research_ensemble | 0.648931443088 | -0.000996 | 6/15 | 0/3 | 6/9/0 | -0.000172 | -0.000767 | -0.001936 | -0.000523 | -0.000700 | -0.000849 | ensemble_route_not_passed |
| E04 | ensemble | equivalence_control | 0.649660839876 | -0.000267 | 7/15 | 1/3 | 7/8/0 | +0.000775 | -0.000156 | -0.002088 | -0.000110 | -0.000533 | -0.000417 | equivalence_control_not_scientific_candidate |
| E05 | ensemble | equivalence_control | 0.649660839876 | -0.000267 | 7/15 | 1/3 | 7/8/0 | +0.000775 | -0.000156 | -0.002088 | -0.000110 | -0.000533 | -0.000417 | equivalence_control_not_scientific_candidate |
| E06 | ensemble | research_ensemble | 0.648820833987 | -0.001107 | 4/15 | 0/3 | 4/11/0 | -0.000696 | -0.001108 | -0.001281 | -0.001078 | -0.000514 | -0.000967 | ensemble_route_not_passed |
| E07 | ensemble | research_ensemble | 0.649877994998 | -0.000050 | 9/15 | 1/3 | 9/6/0 | +0.001050 | +0.000180 | -0.000736 | +0.000349 | +0.000381 | +0.000048 | ensemble_route_not_passed |
| E08 | ensemble | research_ensemble | 0.649753677744 | -0.000174 | 4/15 | 1/3 | 4/11/0 | +0.000501 | -0.000017 | -0.000686 | +0.000255 | +0.000264 | +0.000107 | ensemble_route_not_passed |

Standalone raw risk is the predeclared primary for R00–R08; normalized standalone concordance is reported in `m21_1_ranker_cv_results.json`. Ensemble primary is the accepted ECDF-normalized equal-third average; `ENS` weights, A/B models and ECDF semantics are unchanged.

## 8. Mandatory mechanism comparisons and questions

| Contrast | Clean primary Δ | Fold W/L/T | Nonneg folds | Pos repeats | Bootstrap 95% CI | P(Δ>0) | Pair net equivalent pairs |
|---|---:|---|---:|---:|---|---:|---:|
| R01_CATEGORICAL_FULL − R00_ORIGINAL | +0.006202432913 | 10/5/0 | 10/15 | 3/3 | [-0.001058, +0.013590] | 0.9520 | 1114.0 |
| R02_EXACT_DEDUPLICATED − R00_ORIGINAL | +0.001234984775 | 9/6/0 | 9/15 | 2/3 | [-0.004330, +0.006960] | 0.6630 | 210.0 |
| R02_EXACT_DEDUPLICATED − R01_CATEGORICAL_FULL | -0.004967448139 | 4/11/0 | 4/15 | 0/3 | [-0.010702, +0.000994] | 0.0520 | -904.0 |
| R03_DUPLICATION_ONLY − R00_ORIGINAL | +0.003422039057 | 9/6/0 | 9/15 | 3/3 | [-0.002608, +0.008959] | 0.8590 | 613.0 |
| R03_DUPLICATION_ONLY − R01_CATEGORICAL_FULL | -0.002780393857 | 6/8/1 | 7/15 | 0/3 | [-0.007764, +0.002286] | 0.1310 | -501.0 |
| R06_RESIDUAL_CATEGORICAL − R00_ORIGINAL | -0.003132084432 | 6/9/0 | 6/15 | 0/3 | [-0.007611, +0.001002] | 0.0730 | -578.0 |
| R06_RESIDUAL_CATEGORICAL − R01_CATEGORICAL_FULL | -0.009334517345 | 2/13/0 | 2/15 | 0/3 | [-0.016314, -0.002641] | 0.0035 | -1692.0 |
| R07_PROJECTED_GEOMETRY_ONLY − R00_ORIGINAL | +0.007317809267 | 13/2/0 | 13/15 | 3/3 | [+0.001263, +0.013401] | 0.9915 | 1327.0 |
| R07_PROJECTED_GEOMETRY_ONLY − R01_CATEGORICAL_FULL | +0.001115376353 | 8/7/0 | 8/15 | 2/3 | [-0.002536, +0.005003] | 0.7140 | 213.0 |
| R06_RESIDUAL_CATEGORICAL − R07_PROJECTED_GEOMETRY_ONLY | -0.010449893698 | 1/14/0 | 1/15 | 0/3 | [-0.017999, -0.003001] | 0.0030 | -1905.0 |
| R08_CLINICAL_BLOCK_RIDGE − R00_ORIGINAL | +0.005076370715 | 13/2/0 | 13/15 | 3/3 | [+0.000762, +0.009393] | 0.9885 | 916.0 |
| R08_CLINICAL_BLOCK_RIDGE − R01_CATEGORICAL_FULL | -0.001126062198 | 6/9/0 | 6/15 | 1/3 | [-0.005686, +0.003514] | 0.3190 | -198.0 |
| R08_CLINICAL_BLOCK_RIDGE − R03_DUPLICATION_ONLY | +0.001654331659 | 7/7/1 | 8/15 | 3/3 | [-0.001664, +0.005237] | 0.8280 | 303.0 |
| E01 − E00 | -0.000266689366 | 7/8/0 | 7/15 | 1/3 | [-0.003076, +0.002482] | 0.4140 | -58.0 |
| E02 − E00 | -0.000223689538 | 7/8/0 | 7/15 | 2/3 | [-0.002544, +0.002027] | 0.4300 | -46.0 |
| E03 − E00 | -0.000996086155 | 6/9/0 | 6/15 | 0/3 | [-0.003326, +0.001279] | 0.1915 | -189.0 |
| E06 − E00 | -0.001106695255 | 4/11/0 | 4/15 | 0/3 | [-0.002964, +0.000593] | 0.1120 | -202.0 |
| E07 − E00 | -0.000049534244 | 9/6/0 | 9/15 | 1/3 | [-0.002582, +0.002430] | 0.4850 | -16.0 |
| E08 − E00 | -0.000173851498 | 4/11/0 | 4/15 | 1/3 | [-0.001969, +0.001636] | 0.4265 | -38.0 |
| E02 − E01 | +0.000042999828 | 8/7/0 | 8/15 | 1/3 | [-0.002236, +0.002318] | 0.5175 | 12.0 |
| E03 − E01 | -0.000729396788 | 7/8/0 | 7/15 | 1/3 | [-0.002786, +0.001405] | 0.2410 | -131.0 |
| E06 − E01 | -0.000840005889 | 5/10/0 | 5/15 | 0/3 | [-0.003557, +0.001751] | 0.2760 | -144.0 |
| E07 − E01 | +0.000217155122 | 8/7/0 | 8/15 | 2/3 | [-0.001387, +0.001779] | 0.6095 | 42.0 |
| E08 − E01 | +0.000092837868 | 9/6/0 | 9/15 | 2/3 | [-0.001707, +0.002036] | 0.5320 | 20.0 |

### Direct answers to the scientific questions

- **Q1 Exact deduplication:** R02−R00 clean raw Δ `+0.001234984775`; R02−R01 `-0.004967448139`. R02 exact deduplication gives clean raw delta +0.001234984775 vs R00, and -0.004967448139 vs R01 (historical R01 improvement +0.006202432913); duplicate removal alone retains only a fraction of the historical C01 control gain and is evaluated against the predeclared qualification/robustness gates rather than causal decomposition.
- **Q2 Duplication-only geometry:** R03−R00 `+0.003422039057`; R03−R01 `-0.002780393857`. R03 cross-block X duplication gives clean raw delta +0.003422039057 vs R00 and -0.002780393857 vs R01. This isolates the regularization geometry of duplicating existing X directions without any new categorical dimension; the descriptive ratio to R01 is not a percentage causal attribution.
- **Q3 Residual categorical information:** R06−R00 `-0.003132084432`; R06−R07 `-0.010449893698`. R06 residual-only categorical block gives -0.003132084432 vs R00 and -0.010449893698 vs R07; the projection diagnostics show additional orthogonal directions exist numerically, and the controlled contrast tests whether they improve validated survival ranking.
- **Q4 Projected geometry only:** R07−R00 `+0.007317809267`; R07−R01 `+0.001115376353`. R07 uses only linear combinations in the span of X ([X, X B]) and gives clean raw delta +0.007317809267 vs R00 and +0.001115376353 vs R01; it is mathematically equivalent to the generalized penalty (I+BB^T)^-1 on X.
- **Q5 Clinical-block Ridge:** R08−R00 `+0.005076370715`; R08−R03 `+0.001654331659`. R08 fixed clinical-block Ridge gives clean raw delta +0.005076370715 vs R00 and +0.001654331659 vs R03; deployment-oriented counterpart E08 versus E00 is reported in the locked ensemble route evaluation.
- **Q6 A/B complementarity:** Among research mechanisms, the highest actual ensemble net change versus AB is R07_PROJECTED_GEOMETRY_ONLY (E07) with +919.500 equivalent pairs versus AB and -16.000 versus K03 E00. The reference E00 itself has the largest positive change versus AB because AB omits component C; relative to K03 all research ensembles in this panel are slightly negative or near zero. Standalone disagreement does not automatically change final ensemble ordering.
- **Q7 ECDF normalization:** Aggregate raw and step-ECDF-normalized standalone deltas versus R00 are very close: maximum absolute raw-minus-normalized delta is 0.000068. Raw standalone concordance remains the predeclared primary mechanism metric; fold-level step-ECDF discontinuities and tie behavior are reported separately in the mathematical verification/coefficient reports.
- **Q8 Coefficient redistribution/stability:** Signed-class-merged fold-to-fold cosine means are R00 0.9096, R03 0.9205, R07 0.7997, R08 0.9204, R06 0.6909. R03 and R08 are as direction-stable as or more stable than R00; R07 shows moderate coefficient redistribution/instability with equivalent L2 norm 0.3856 versus R00 0.2319; R06 is least stable and negative. Raw duplicate-split coefficients are not interpreted as independent feature importance.

## 9. Dedicated A/B complementarity and margin-bin audit

AB=(A_norm+B_norm)/2 is a diagnostic reference only, not a deployment candidate. Pair correction classifications use the actual arithmetic ensemble score difference; margin bins use absolute AB average-score margin `|AB_i-AB_j|=|margin_AB|/2` with fixed bins. The full definitions, overlapping-stratum caveats and 15-fold pair counts are in the JSON reports.

| Ranker | Raw C | Normalized C | Ensemble C | Ensemble−AB primary Δ | Ensemble vs AB recovered/lost/net | Ensemble vs K03 recovered/lost/net | Ensemble corrects AB errors | Ensemble reverses correct AB | Within-fold Spearman vs AB mean |
|---|---:|---:|---:|---:|---|---|---:|---:|---:|
| R00_ORIGINAL | 0.629850836971 | 0.629902710470 | 0.649927529242 | +0.005051698351 | 7725.50/6790.00/+935.50 | 0.00/0.00/+0.00 | 7685 | 6759 | 0.694345 |
| R01_CATEGORICAL_FULL | 0.636053269884 | 0.636108483273 | 0.649660839876 | +0.004785008985 | 6768.00/5890.50/+877.50 | 2676.00/2734.00/-58.00 | 6733 | 5857 | 0.763473 |
| R02_EXACT_DEDUPLICATED | 0.631085821745 | 0.631077412244 | 0.649703839704 | +0.004828008813 | 7464.50/6575.00/+889.50 | 2131.50/2177.50/-46.00 | 7429 | 6541 | 0.716342 |
| R03_DUPLICATION_ONLY | 0.633272876027 | 0.633346854681 | 0.648931443088 | +0.004055612197 | 6946.00/6199.50/+746.50 | 1760.50/1949.50/-189.00 | 6908 | 6166 | 0.741572 |
| R04_RANK_COMPRESSED_EQUIVALENT | 0.636053269884 | 0.636108483273 | 0.649660839876 | +0.004785008985 | 6768.00/5890.50/+877.50 | 2676.00/2734.00/-58.00 | 6733 | 5857 | 0.763473 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | 0.636053269884 | 0.636108483273 | 0.649660839876 | +0.004785008985 | 6768.00/5890.50/+877.50 | 2676.00/2734.00/-58.00 | 6733 | 5857 | 0.763473 |
| R06_RESIDUAL_CATEGORICAL | 0.626718752539 | 0.626702663683 | 0.648820833987 | +0.003945003096 | 7605.00/6871.50/+733.50 | 1594.50/1796.50/-202.00 | 7571 | 6834 | 0.700289 |
| R07_PROJECTED_GEOMETRY_ONLY | 0.637168646237 | 0.637164492380 | 0.649877994998 | +0.005002164107 | 6792.50/5873.00/+919.50 | 2310.00/2326.00/-16.00 | 6758 | 5838 | 0.755200 |
| R08_CLINICAL_BLOCK_RIDGE | 0.634927207686 | 0.634953430559 | 0.649753677744 | +0.004877846853 | 7065.50/6168.00/+897.50 | 1519.50/1557.50/-38.00 | 7029 | 6133 | 0.739935 |

### Fixed absolute AB average-score margin bins (actual ensemble net contribution)

| Ranker | Bin | Pair support | AB C | Candidate C | K03 C | Candidate ensemble C | Recovered | Lost | Net |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R00_ORIGINAL | [0,0.025) | 9062 | 0.510759 | 0.533602 | 0.536305 | 0.536305 | 2130.00 | 1898.50 | +231.50 |
| R00_ORIGINAL | [0.025,0.05) | 8942 | 0.524603 | 0.545739 | 0.546634 | 0.546634 | 1619.00 | 1422.00 | +197.00 |
| R00_ORIGINAL | [0.05,0.10) | 17111 | 0.540763 | 0.547747 | 0.553825 | 0.553825 | 2077.50 | 1854.00 | +223.50 |
| R00_ORIGINAL | [0.10,0.20) | 32030 | 0.573931 | 0.564471 | 0.580752 | 0.580752 | 1566.50 | 1348.00 | +218.50 |
| R00_ORIGINAL | [0.20,1.00] | 116391 | 0.699530 | 0.674249 | 0.700088 | 0.700088 | 332.50 | 267.50 | +65.00 |
| R01_CATEGORICAL_FULL | [0,0.025) | 9062 | 0.510759 | 0.532278 | 0.536305 | 0.532719 | 2065.50 | 1866.50 | +199.00 |
| R01_CATEGORICAL_FULL | [0.025,0.05) | 8942 | 0.524603 | 0.540315 | 0.546634 | 0.547529 | 1533.50 | 1328.50 | +205.00 |
| R01_CATEGORICAL_FULL | [0.05,0.10) | 17111 | 0.540763 | 0.545000 | 0.553825 | 0.556689 | 1824.00 | 1551.50 | +272.50 |
| R01_CATEGORICAL_FULL | [0.10,0.20) | 32030 | 0.573931 | 0.564237 | 0.580752 | 0.578224 | 1159.00 | 1021.50 | +137.50 |
| R01_CATEGORICAL_FULL | [0.20,1.00] | 116391 | 0.699530 | 0.684812 | 0.700088 | 0.700076 | 186.00 | 122.50 | +63.50 |
| R02_EXACT_DEDUPLICATED | [0,0.025) | 9062 | 0.510759 | 0.535092 | 0.536305 | 0.537519 | 2125.50 | 1883.00 | +242.50 |
| R02_EXACT_DEDUPLICATED | [0.025,0.05) | 8942 | 0.524603 | 0.545683 | 0.546634 | 0.546913 | 1624.00 | 1424.50 | +199.50 |
| R02_EXACT_DEDUPLICATED | [0.05,0.10) | 17111 | 0.540763 | 0.547747 | 0.553825 | 0.553679 | 1999.50 | 1778.50 | +221.00 |
| R02_EXACT_DEDUPLICATED | [0.10,0.20) | 32030 | 0.573931 | 0.561505 | 0.580752 | 0.578208 | 1420.50 | 1283.50 | +137.00 |
| R02_EXACT_DEDUPLICATED | [0.20,1.00] | 116391 | 0.699530 | 0.676663 | 0.700088 | 0.700299 | 295.00 | 205.50 | +89.50 |
| R03_DUPLICATION_ONLY | [0,0.025) | 9062 | 0.510759 | 0.530291 | 0.536305 | 0.531947 | 2071.00 | 1879.00 | +192.00 |
| R03_DUPLICATION_ONLY | [0.025,0.05) | 8942 | 0.524603 | 0.541434 | 0.546634 | 0.541769 | 1504.50 | 1351.00 | +153.50 |
| R03_DUPLICATION_ONLY | [0.05,0.10) | 17111 | 0.540763 | 0.545965 | 0.553825 | 0.555111 | 1906.50 | 1661.00 | +245.50 |
| R03_DUPLICATION_ONLY | [0.10,0.20) | 32030 | 0.573931 | 0.564377 | 0.580752 | 0.577022 | 1244.00 | 1145.00 | +99.00 |
| R03_DUPLICATION_ONLY | [0.20,1.00] | 116391 | 0.699530 | 0.680426 | 0.700088 | 0.700015 | 220.00 | 163.50 | +56.50 |
| R04_RANK_COMPRESSED_EQUIVALENT | [0,0.025) | 9062 | 0.510759 | 0.532278 | 0.536305 | 0.532719 | 2065.50 | 1866.50 | +199.00 |
| R04_RANK_COMPRESSED_EQUIVALENT | [0.025,0.05) | 8942 | 0.524603 | 0.540315 | 0.546634 | 0.547529 | 1533.50 | 1328.50 | +205.00 |
| R04_RANK_COMPRESSED_EQUIVALENT | [0.05,0.10) | 17111 | 0.540763 | 0.545000 | 0.553825 | 0.556689 | 1824.00 | 1551.50 | +272.50 |
| R04_RANK_COMPRESSED_EQUIVALENT | [0.10,0.20) | 32030 | 0.573931 | 0.564237 | 0.580752 | 0.578224 | 1159.00 | 1021.50 | +137.50 |
| R04_RANK_COMPRESSED_EQUIVALENT | [0.20,1.00] | 116391 | 0.699530 | 0.684812 | 0.700088 | 0.700076 | 186.00 | 122.50 | +63.50 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | [0,0.025) | 9062 | 0.510759 | 0.532278 | 0.536305 | 0.532719 | 2065.50 | 1866.50 | +199.00 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | [0.025,0.05) | 8942 | 0.524603 | 0.540315 | 0.546634 | 0.547529 | 1533.50 | 1328.50 | +205.00 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | [0.05,0.10) | 17111 | 0.540763 | 0.545000 | 0.553825 | 0.556689 | 1824.00 | 1551.50 | +272.50 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | [0.10,0.20) | 32030 | 0.573931 | 0.564237 | 0.580752 | 0.578224 | 1159.00 | 1021.50 | +137.50 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | [0.20,1.00] | 116391 | 0.699530 | 0.684812 | 0.700088 | 0.700076 | 186.00 | 122.50 | +63.50 |
| R06_RESIDUAL_CATEGORICAL | [0,0.025) | 9062 | 0.510759 | 0.533105 | 0.536305 | 0.536140 | 2120.50 | 1890.50 | +230.00 |
| R06_RESIDUAL_CATEGORICAL | [0.025,0.05) | 8942 | 0.524603 | 0.539421 | 0.546634 | 0.542608 | 1629.50 | 1468.50 | +161.00 |
| R06_RESIDUAL_CATEGORICAL | [0.05,0.10) | 17111 | 0.540763 | 0.545263 | 0.553825 | 0.551926 | 2035.00 | 1844.00 | +191.00 |
| R06_RESIDUAL_CATEGORICAL | [0.10,0.20) | 32030 | 0.573931 | 0.555635 | 0.580752 | 0.577677 | 1512.00 | 1392.00 | +120.00 |
| R06_RESIDUAL_CATEGORICAL | [0.20,1.00] | 116391 | 0.699530 | 0.672492 | 0.700088 | 0.699801 | 308.00 | 276.50 | +31.50 |
| R07_PROJECTED_GEOMETRY_ONLY | [0,0.025) | 9062 | 0.510759 | 0.540885 | 0.536305 | 0.538292 | 2075.50 | 1826.00 | +249.50 |
| R07_PROJECTED_GEOMETRY_ONLY | [0.025,0.05) | 8942 | 0.524603 | 0.544285 | 0.546634 | 0.547193 | 1511.50 | 1309.50 | +202.00 |
| R07_PROJECTED_GEOMETRY_ONLY | [0.05,0.10) | 17111 | 0.540763 | 0.551341 | 0.553825 | 0.557770 | 1851.00 | 1560.00 | +291.00 |
| R07_PROJECTED_GEOMETRY_ONLY | [0.10,0.20) | 32030 | 0.573931 | 0.568389 | 0.580752 | 0.577880 | 1166.50 | 1040.00 | +126.50 |
| R07_PROJECTED_GEOMETRY_ONLY | [0.20,1.00] | 116391 | 0.699530 | 0.683502 | 0.700088 | 0.699964 | 188.00 | 137.50 | +50.50 |
| R08_CLINICAL_BLOCK_RIDGE | [0,0.025) | 9062 | 0.510759 | 0.533160 | 0.536305 | 0.535367 | 2085.00 | 1862.00 | +223.00 |
| R08_CLINICAL_BLOCK_RIDGE | [0.025,0.05) | 8942 | 0.524603 | 0.545068 | 0.546634 | 0.543614 | 1537.00 | 1367.00 | +170.00 |
| R08_CLINICAL_BLOCK_RIDGE | [0.05,0.10) | 17111 | 0.540763 | 0.548478 | 0.553825 | 0.556133 | 1912.50 | 1649.50 | +263.00 |
| R08_CLINICAL_BLOCK_RIDGE | [0.10,0.20) | 32030 | 0.573931 | 0.567125 | 0.580752 | 0.579582 | 1305.00 | 1124.00 | +181.00 |
| R08_CLINICAL_BLOCK_RIDGE | [0.20,1.00] | 116391 | 0.699530 | 0.681328 | 0.700088 | 0.700050 | 226.00 | 165.50 | +60.50 |

## 10. Effective regularization and coefficient stability

| Ranker | Parameter count mean [min,max] | Design rank mean [min,max] | Design condition mean [min,max] | Raw L1/L2 mean | Equivalent L1/L2 mean | Fold-to-fold merged cosine mean [min,max] |
|---|---:|---:|---:|---|---:|---:|
| R00_ORIGINAL | 149.33 [147.00, 151.00] | 149.33 [147.00, 151.00] | 304.25 [126.55, 465.74] | 2.0771/0.2319 | 2.0771/0.2319 | 0.9096 [0.8722, 0.9438] |
| R01_CATEGORICAL_FULL | 208.33 [206.00, 210.00] | 163.20 [161.00, 165.00] | 315.68 [132.33, 481.56] | 2.5991/0.2414 | 2.5991/0.2414 | 0.9167 [0.8663, 0.9513] |
| R02_EXACT_DEDUPLICATED | 177.47 [175.00, 179.00] | 163.20 [161.00, 165.00] | 312.70 [131.43, 478.68] | 2.4000/0.2412 | 2.4000/0.2412 | 0.9038 [0.8580, 0.9356] |
| R03_DUPLICATION_ONLY | 180.20 [178.00, 182.00] | 149.33 [147.00, 151.00] | 306.30 [127.30, 468.15] | 2.2791/0.2321 | 2.2791/0.2891 | 0.9205 [0.8746, 0.9513] |
| R04_RANK_COMPRESSED_EQUIVALENT | 163.20 [161.00, 165.00] | 163.20 [161.00, 165.00] | 315.68 [132.33, 481.56] | 2.0834/0.2414 | 2.5991/0.2414 | 0.9167 [0.8663, 0.9513] |
| R05_GENERALIZED_RIDGE_EQUIVALENT | 163.20 [161.00, 165.00] | 163.20 [161.00, 165.00] | 1.00 [1.00, 1.00] | 100.0945/12.9686 | 2.5991/0.2414 | 0.9167 [0.8663, 0.9513] |
| R06_RESIDUAL_CATEGORICAL | 163.20 [161.00, 165.00] | 163.20 [161.00, 165.00] | 304.25 [126.55, 465.74] | 2.2327/0.2380 | 2.8994/0.3102 | 0.6909 [0.2312, 0.8921] |
| R07_PROJECTED_GEOMETRY_ONLY | 208.33 [206.00, 210.00] | 149.33 [147.00, 151.00] | 81.39 [62.68, 104.30] | 2.5620/0.2369 | 3.1170/0.3856 | 0.7997 [0.4333, 0.9227] |
| R08_CLINICAL_BLOCK_RIDGE | 149.33 [147.00, 151.00] | 149.33 [147.00, 151.00] | 304.25 [126.55, 465.74] | 2.2982/0.2826 | 2.2982/0.2826 | 0.9204 [0.8807, 0.9499] |

Key penalty/geometry definitions: R01 isotropic λ=1 on W (exact duplicate class effective λ/m); R02 ordinary λ=1 on retained canonical columns with removed duplicates absent; R03 X plus signed X copies for cross-block X/Z duplicate multiplicities; R04 orthonormal thin-SVD compression of W without restandardization; R05 pivoted-QR basis B and generalized penalty P=(A A^T)^-1 with minimum-norm recovery; R06 [X, residual compressed Z] with original scale preserved/no whitening; R07 [X, X B] equivalent to generalized penalty (I+B B^T)^-1 on X; R08 fixed diagonal λ_clinical=0.5 for direct encoded columns of the 19 M21 fields and λ_other=1.0 otherwise. Full per-fold details, duplicate coefficient-splitting checks, group-level energy/contribution summaries and effective-penalty diagnostics are in `m21_1_effective_regularization.json` and `m21_1_coefficient_stability.json`.

## 11. Bootstrap uncertainty

Paired patient-level stratified bootstrap B=2000, seed=3201, fixed OOF predictions, common patient weights across all 18 models and repeats; valid replicates `2000`, skipped/invalid `0`. Frequencies are not posterior probabilities and do not establish independent confirmation.

| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T |
|---|---:|---:|---:|---|---:|---|
| R01_CATEGORICAL_FULL − R00_ORIGINAL | +0.006202432913 | +0.006155707914 | 0.003670744515 | [-0.001058262651, +0.013590261387] | 0.9520 | 10/5/0 |
| R02_EXACT_DEDUPLICATED − R00_ORIGINAL | +0.001234984775 | +0.001250548821 | 0.002919860039 | [-0.004329596671, +0.006959993804] | 0.6630 | 9/6/0 |
| R02_EXACT_DEDUPLICATED − R01_CATEGORICAL_FULL | -0.004967448139 | -0.004905159093 | 0.003011295670 | [-0.010702316498, +0.000994161373] | 0.0520 | 4/11/0 |
| R03_DUPLICATION_ONLY − R00_ORIGINAL | +0.003422039057 | +0.003310762489 | 0.003013316553 | [-0.002608181262, +0.008959146317] | 0.8590 | 9/6/0 |
| R06_RESIDUAL_CATEGORICAL − R00_ORIGINAL | -0.003132084432 | -0.003176096003 | 0.002205783691 | [-0.007610582877, +0.001002477924] | 0.0730 | 6/9/0 |
| R07_PROJECTED_GEOMETRY_ONLY − R00_ORIGINAL | +0.007317809267 | +0.007263740196 | 0.003225956620 | [+0.001262950505, +0.013400540075] | 0.9915 | 13/2/0 |
| R08_CLINICAL_BLOCK_RIDGE − R00_ORIGINAL | +0.005076370715 | +0.005022112996 | 0.002271929310 | [+0.000761655271, +0.009393273865] | 0.9885 | 13/2/0 |
| R08_CLINICAL_BLOCK_RIDGE − R01_CATEGORICAL_FULL | -0.001126062198 | -0.001133594918 | 0.002382971407 | [-0.005685964141, +0.003513702002] | 0.3190 | 6/9/0 |
| R08_CLINICAL_BLOCK_RIDGE − R03_DUPLICATION_ONLY | +0.001654331659 | +0.001711350507 | 0.001769208624 | [-0.001663999928, +0.005237341121] | 0.8280 | 7/7/1 |
| E01 − E00 | -0.000266689366 | -0.000290603447 | 0.001418058440 | [-0.003075810453, +0.002481903293] | 0.4140 | 7/8/0 |
| E02 − E00 | -0.000223689538 | -0.000221271112 | 0.001161000955 | [-0.002544166547, +0.002027080415] | 0.4300 | 7/8/0 |
| E03 − E00 | -0.000996086155 | -0.001032945675 | 0.001175025758 | [-0.003326208958, +0.001278660668] | 0.1915 | 6/9/0 |
| E06 − E00 | -0.001106695255 | -0.001112005574 | 0.000916100040 | [-0.002963873544, +0.000592759159] | 0.1120 | 4/11/0 |
| E07 − E00 | -0.000049534244 | -0.000070891894 | 0.001263538577 | [-0.002582014905, +0.002430154151] | 0.4850 | 9/6/0 |
| E08 − E00 | -0.000173851498 | -0.000193275022 | 0.000931396717 | [-0.001968605382, +0.001635861613] | 0.4265 | 4/11/0 |

Full 35 predeclared comparisons including all diagnostic AB marginal ensemble contrasts and supplementary equivalence controls are in `m21_1_paired_comparisons.json`.

## 12. Robustness, schedule and representation stresses

All 18 models were evaluated on all 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 new M21 validation-only R/M/T/S unknown stresses) using clean-fitted states with unchanged outcomes. Worst score deltas use candidate minimum scenario score minus reference minimum scenario score; worst paired scenario deltas and mean matched deltas are separately reported in JSON.

| Model | Ref | Worst frozen score Δ | Worst frozen paired Δ | Mean frozen Δ | Worst M12C block score Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Invariant scenarios (primary) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| R00_ORIGINAL | R00_ORIGINAL | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/30 |
| R01_CATEGORICAL_FULL | R00_ORIGINAL | +0.007567 | +0.005270 | +0.006344 | +0.007567 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | 6/30 |
| R02_EXACT_DEDUPLICATED | R00_ORIGINAL | +0.002704 | +0.000262 | +0.001062 | +0.002704 | +0.001559 | +0.001308 | +0.001283 | +0.000964 | 6/30 |
| R03_DUPLICATION_ONLY | R00_ORIGINAL | +0.002684 | +0.002611 | +0.003696 | +0.002684 | -0.003812 | +0.002201 | +0.004098 | +0.003678 | 6/30 |
| R04_RANK_COMPRESSED_EQUIVALENT | R00_ORIGINAL | +0.007567 | +0.005270 | +0.006344 | +0.007567 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | 6/30 |
| R05_GENERALIZED_RIDGE_EQUIVALENT | R00_ORIGINAL | +0.007567 | +0.005270 | +0.006344 | +0.007567 | -0.001659 | +0.004519 | +0.006575 | +0.005962 | 6/30 |
| R06_RESIDUAL_CATEGORICAL | R00_ORIGINAL | -0.001829 | -0.004770 | -0.003248 | -0.001829 | -0.003400 | -0.003164 | -0.003090 | -0.002924 | 6/30 |
| R07_PROJECTED_GEOMETRY_ONLY | R00_ORIGINAL | +0.007663 | +0.006591 | +0.007782 | +0.007663 | +0.000769 | +0.005953 | +0.008232 | +0.007407 | 6/30 |
| R08_CLINICAL_BLOCK_RIDGE | R00_ORIGINAL | +0.005384 | +0.004669 | +0.005100 | +0.005384 | +0.000206 | +0.003986 | +0.005561 | +0.005195 | 6/30 |
| E00 | E00 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/30 |
| E01 | E00 | +0.000775 | -0.000951 | -0.000156 | +0.000201 | -0.002060 | -0.000113 | -0.000527 | -0.000423 | 6/30 |
| E02 | E00 | +0.000820 | -0.000755 | -0.000063 | +0.000709 | -0.000402 | -0.000017 | -0.000380 | -0.000264 | 6/30 |
| E03 | E00 | -0.000172 | -0.001448 | -0.000767 | -0.000591 | -0.001936 | -0.000523 | -0.000700 | -0.000849 | 6/30 |
| E04 | E00 | +0.000775 | -0.000951 | -0.000156 | +0.000206 | -0.002088 | -0.000110 | -0.000533 | -0.000417 | 6/30 |
| E05 | E00 | +0.000775 | -0.000951 | -0.000156 | +0.000206 | -0.002088 | -0.000110 | -0.000533 | -0.000417 | 6/30 |
| E06 | E00 | -0.000696 | -0.001585 | -0.001108 | -0.000415 | -0.001281 | -0.001078 | -0.000514 | -0.000967 | 6/30 |
| E07 | E00 | +0.001050 | -0.000552 | +0.000180 | +0.000664 | -0.000736 | +0.000349 | +0.000381 | +0.000048 | 6/30 |
| E08 | E00 | +0.000501 | -0.000580 | -0.000017 | +0.000090 | -0.000686 | +0.000255 | +0.000264 | +0.000107 | 6/30 |

Exact-invariant scenario lists were derived from actual predictions (tolerance 1e-12). The M20/M21 reference invariant classification (`S01`, `S04`, `M12C_S_TOX_DETAIL_UNAVAILABLE`, `M12C_S_TOXICITY_ABSENT`, `M12C_S_MH_DETAIL_ABSENT`, `M12C_S_CM_DETAIL_ABSENT`) was verified for R00/R01/E00/E01. Invariant scenarios are not counted as independent robustness evidence.

## 13. Prospective decision-rule evaluation

### 13.1 Mechanism qualification (eligible R02, R03, R06, R07, R08 vs R00)

| Mechanism | Clean raw Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Mean schedule Δ | Reproduces >=half R01 descriptive benchmark? | Qualifies | Failed checks |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| R02_EXACT_DEDUPLICATED | +0.001234984775 | 9/15 | 2/3 | +0.002704211385 | +0.001062096332 | +0.000964093972 | False | False | clean_raw_delta_gate |
| R03_DUPLICATION_ONLY | +0.003422039057 | 9/15 | 3/3 | +0.002684442272 | +0.003695929655 | +0.003678163069 | True | True | none |
| R06_RESIDUAL_CATEGORICAL | -0.003132084432 | 6/15 | 0/3 | -0.001829339243 | -0.003247518935 | -0.002924476578 | False | False | clean_raw_delta_gate, nonnegative_fold_gate, positive_repeat_gate, mean_frozen_score_delta_gate, mean_schedule_score_delta_gate |
| R07_PROJECTED_GEOMETRY_ONLY | +0.007317809267 | 13/15 | 3/3 | +0.007663174550 | +0.007782046992 | +0.007406827444 | True | True | none |
| R08_CLINICAL_BLOCK_RIDGE | +0.005076370715 | 13/15 | 3/3 | +0.005383587348 | +0.005100039402 | +0.005195108596 | True | True | none |

Historical R01 standalone delta vs R00: `+0.006202432913`; half descriptive benchmark `+0.003101216457` (not a causal decomposition).

### 13.2 Ensemble routes (eligible E02, E03, E06, E07, E08 vs E00)

| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| E02 | -0.000223689538 | 7/15 | 2/3 | +0.000819672705 | -0.000063002271 | -0.000402308812 | -0.000379804519 | -0.000263601684 | False | False | False |
| E03 | -0.000996086155 | 6/15 | 0/3 | -0.000172059980 | -0.000767310955 | -0.001935815876 | -0.000699913657 | -0.000849201303 | False | False | False |
| E06 | -0.001106695255 | 4/15 | 0/3 | -0.000695744353 | -0.001108382104 | -0.001281373463 | -0.000514198042 | -0.000966946276 | False | False | False |
| E07 | -0.000049534244 | 9/15 | 1/3 | +0.001049529144 | +0.000179783615 | -0.000736288690 | +0.000381432154 | +0.000048358153 | False | False | False |
| E08 | -0.000173851498 | 4/15 | 1/3 | +0.000500515179 | -0.000017178673 | -0.000685928902 | +0.000264491667 | +0.000106889932 | False | False | False |

**Principal status:** `M21_1_REGULARIZATION_MECHANISM_PROMISING`. Qualifying regularization mechanisms: `R03_DUPLICATION_ONLY, R07_PROJECTED_GEOMETRY_ONLY, R08_CLINICAL_BLOCK_RIDGE`; R06 categorical information qualifies: `False`; R02 deduplication-only qualifies: `False`. No status authorizes automatic deployment, promotion or notebook submission.

## 14. Resources, limitations and next action

- Measured campaign context: prepare `60.26` s; reference `3.39` s; protected audit `0.13` s; synthetic verification `0.09` s; fold execution `76.91` s; first complete outer fold `5.00` s; full runtime/resource measurements are in `m21_1_runtime_resources.json`.
- CPU-only; one worker; BLAS/OpenMP threads capped; private ignored atomic checkpoints under `artifacts/m21_1/`; committed reports are aggregate-only with no patient identifiers.
- Limitations: exploratory reuse of the same frozen 974 development outcomes across many historical milestones; repeated overlapping folds are not independent; fixed-OOF bootstrap omits refitting/preprocessing/projection/penalty/model selection uncertainty; no independent confirmation remains after K04; no trial-domain outcomes or leaderboard generalization are locally observable; multiple comparisons are reported without multiplicity adjustment; no causal/clinical/treatment claims.
- M21.1 did not perform any penalty/regularization sweep, seed search, feature search, ensemble weight optimization, mechanism combination, full-data refit, confirmation access, notebook generation, Kaggle execution or submission.
- Recommended next action: Architect review and separate Owner authorization. If negative, do not search additional penalty constants, weights, combinations or folds; retain K03/K04.1a as immutable reference deployment.

## 15. Evidence paths and hashes

Authoritative outputs: `configs/m21_1_regularization_decomposition.json`; `reports/m21_1_reference_reconstruction.json`; `reports/m21_1_matrix_redundancy_audit.json`; `reports/m21_1_duplicate_equivalence_classes.json`; `reports/m21_1_projection_diagnostics.json`; `reports/m21_1_mathematical_verification.json`; `reports/m21_1_ranker_cv_results.json`; `reports/m21_1_ensemble_cv_results.json`; `reports/m21_1_mechanism_comparisons.json`; `reports/m21_1_effective_regularization.json`; `reports/m21_1_coefficient_stability.json`; `reports/m21_1_ab_complementarity.json`; `reports/m21_1_ab_margin_decomposition.json`; `reports/m21_1_targeted_pair_results.json`; `reports/m21_1_paired_comparisons.json`; `reports/m21_1_robustness_results.json`; `reports/m21_1_schedule_results.json`; `reports/m21_1_decision_assessment.json`; `reports/m21_1_candidate_comparison.csv`; `reports/m21_1_runtime_resources.json`; `reports/m21_1_protected_evidence_audit.json`; `scripts/run_m21_1_campaign.py`; code `src/novartis_pfs/m21_1/`; tests `tests/test_m21_1_*.py`; private checkpoints only ignored `artifacts/m21_1/`. The final run-summary JSON records exact SHA-256 hashes for all deterministic report artifacts.

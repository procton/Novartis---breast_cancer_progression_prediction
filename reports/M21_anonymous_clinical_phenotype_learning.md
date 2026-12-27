# M21 — Anonymous clinical phenotype representation learning

**Principal status:** `M21_NEGATIVE_SCREENING_RESULT`

**Starting checkpoint:** `2198ddbe40d217a60e6f8c733f0975b2f16d672c`

**Config SHA-256:** `3de769e135401355dfd6a63c2677ee9b9c6f7f0ceffb988dc9757b60aeb0c96a`

**Experiment fingerprint:** `99d691517abb7aed30a0b9e2fc0f1b32dad546b32e7679fe71d8174d5dad6da0`

**Deployment disposition:** K03/K04.1a remain unchanged; no automatic promotion, notebook or submission

## 1. Executive summary

- Reference reconstruction: **PASS**; K03 clean `0.649927529242`; C00 raw component-C primary `0.629850836971` and normalized accepted component-C `0.629902710470`; training-only ECDF reconstruction max diff `0.0`.
- Categorical audit: 19 permitted baseline fields; verified M19R all-raw tuple pattern counts R/M/T = 15/37/9 (R includes 8 incomplete missing-pattern states; complete R/M/T/S = 7/37/9/15).
- Representation synthetic verification: **PASS** (80 checks) before survival evaluation.
- Panel: 11 standalone linear rankers + 11 corresponding fixed equal-weight ensembles + 2 tree controls + 1 tree-replacement ensemble = **25 evaluation rows** on all 15 frozen development outer folds.
- Final principal status: **`M21_NEGATIVE_SCREENING_RESULT`**.

## 2. Scope, preservation and leakage controls

- CPU-only; frozen 974 development patients (515 events/459 censored); 15 frozen outer folds (seeds 2027/2028/2029 × five folds); no confirmation/hidden-test access, full-1,146 refit, external data, GPU/CUDA, PyTorch/TensorFlow, new dependencies, notebook or submission.
- All representation dictionaries, rare-category pooling, missing/unknown mappings, centering/scaling, MCA/NMF/LCA/masked parameters and survival preprocessing were fitted on outer-training covariates only; validation outcomes were never provided to representation APIs.
- Query transforms are patient-local and invariant to row order, batch composition and patient identifiers; strict lifecycle fit/transform/release verified synthetically.
- `reports/M20_1_reporting_erratum.md` records and corrects the M20 completion-summary attribution without modifying any historical M20 file or rerunning M20 training.
- Historical README/docs/ARCHITECTURE/VALIDATION hash locks preserved; architecture/validation details are recorded in this report and versioned M21 JSON evidence.

## 3. Categorical information audit

| Tuple group | All raw distinct patterns | Complete distinct | Incomplete distinct | Incomplete patients | Rare patterns (<20) | Rare patient fraction | Complete-pattern entropy (nats) | Effective cardinality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R | 15 | 7 | 8 | 124 | 11 | 0.057495 | 0.554583 | 1.7412 |
| M | 37 | 37 | 0 | 0 | 24 | 0.148871 | 2.733442 | 15.3858 |
| T | 9 | 9 | 0 | 0 | 6 | 0.034908 | 0.841565 | 2.3200 |
| S | 24 | 15 | 9 | 56 | 16 | 0.028747 | 1.773090 | 5.8890 |

- Pairwise categorical Cramér's V: mean `0.095424`, max `0.863936`; fields compared `19`.
- Constant or near-constant fields: metastatic_location_slot_3, therapy_class_chemotherapy, stage_baseline
- Category identities are raw opaque permitted values; no masked identity mapping or clinical phenotype naming was performed.

## 4. Representation definitions and synthetic verification

- **Family A (joint tuples):** R/M/T/S tuples with fold-local support >=20; complete levels below support pooled to `OTHER_SUPPORTED_PATTERN`; incomplete represented separately; one-hot deterministic ordering; no unrestricted Cartesian product. C04 replaces 18 direct R/M/T/S component-C raw features; C05 appends to full component C; C06 replaces 15 R/M/T raw features and retains independent stage representation.
- **Family B (MCA4):** deterministic fold-local correspondence analysis on rare-pooled 19-field disjunctive matrix, four dimensions, training-only column masses/right vectors, deterministic sign orientation, degenerate directions zeroed, neutral training-marginal fallback for unseen categories.
- **Family C (NMF4):** deterministic NNDSVD-style positive-part SVD initialization with 1e-6 zero floor, Frobenius multiplicative updates with L2 0.01, max iterations 2000/tolerance 5e-4, unit-norm factor rows, deterministic factor sorting, independent per-row NNLS L2 projection onto frozen basis.
- **Family D (LCA4):** four-class finite mixture of the original 19 multinomial categorical fields with Dirichlet alpha 1.0 smoothing, deterministic perturbed empirical initialization, stable log-domain EM, missing/unseen fields marginalized, empty profile returns training prior, deterministic class order; four posterior probabilities appended.
- **Family E (masked reconstruction):** shared single tanh hidden layer to 4-d latent, 19 strict field-masked paths, field-specific softmax decoders, field-balanced regularized cross-entropy (L2 0.001), deterministic bounded L-BFGS-B, analytic gradients verified by finite differences; deployment embedding is arithmetic mean of field-masked latents.
- **Matched controls:** C00 unchanged component C; C01 independent rare-pooled categorical expansion; C02 training-centered deterministic SVD4; C03 fixed-seed random projection (seed 20261227); TREE0 accepted component B; TREE1 component B + Family A tuple append; ENS_TREE1 fixed equal thirds A/TREE1/C00.
- Synthetic verification report `m21_representation_verification.json`: **True**, 80 checks including strict masking, finite-difference gradients, missing/unseen, 19/20 threshold, row/batch/ID/outcome invariance, serialization/reload parity and release lifecycle.

## 5. Complete 25-row clean validation comparison

| Candidate | Panel | Mode | Clean primary | Δ vs comparator | Nonneg folds | Pos repeats | W/L/T | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress score Δ | Worst schedule score Δ | Decision |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| C00_CTRL_ORIGINAL | ranker | raw_standalone_linear_risk | 0.629850836971 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative reference |
| C01_CTRL_INDEPENDENT_CATEGORICAL | ranker | raw_standalone_linear_risk | 0.636053269884 | +0.006202 | 10/15 | 3/3 | 10/5/0 | +0.007567 | +0.006344 | -0.001659 | +0.006575 | diagnostic_control_not_eligible |
| C02_CTRL_SVD4 | ranker | raw_standalone_linear_risk | 0.629116627948 | -0.000734 | 8/15 | 0/3 | 8/7/0 | -0.000379 | -0.000773 | -0.000751 | -0.000649 | diagnostic_control_not_eligible |
| C03_CTRL_RANDOM4 | ranker | raw_standalone_linear_risk | 0.631314619567 | +0.001464 | 11/15 | 3/3 | 11/4/0 | +0.000958 | +0.001811 | +0.001194 | +0.001599 | diagnostic_control_not_eligible |
| C04_JOINT_REPLACE | ranker | raw_standalone_linear_risk | 0.623677050368 | -0.006174 | 4/15 | 0/3 | 4/11/0 | -0.009562 | -0.007467 | +0.003491 | -0.006131 | mechanism_not_promising |
| C05_JOINT_APPEND | ranker | raw_standalone_linear_risk | 0.630776702027 | +0.000926 | 7/15 | 2/3 | 7/8/0 | -0.001048 | +0.000262 | -0.000363 | +0.000959 | mechanism_not_promising |
| C06_JOINT_NO_STAGE | ranker | raw_standalone_linear_risk | 0.624996772801 | -0.004854 | 3/15 | 0/3 | 3/12/0 | -0.008503 | -0.006115 | +0.005247 | -0.004623 | mechanism_not_promising |
| C07_MCA4_APPEND | ranker | raw_standalone_linear_risk | 0.629635042631 | -0.000216 | 8/15 | 1/3 | 8/7/0 | +0.000282 | -0.000282 | -0.001017 | -0.000526 | mechanism_not_promising |
| C08_NMF4_APPEND | ranker | raw_standalone_linear_risk | 0.628906120629 | -0.000945 | 6/15 | 0/3 | 6/9/0 | -0.000085 | -0.000691 | -0.000486 | -0.000754 | mechanism_not_promising |
| C09_LCA4_APPEND | ranker | raw_standalone_linear_risk | 0.628841042095 | -0.001010 | 4/15 | 0/3 | 2/11/2 | -0.001054 | -0.000991 | -0.000738 | -0.001048 | mechanism_not_promising |
| C10_MASKED4_APPEND | ranker | raw_standalone_linear_risk | 0.629774165274 | -0.000077 | 6/15 | 1/3 | 5/9/1 | +0.000696 | -0.000110 | -0.000102 | -0.000245 | mechanism_not_promising |
| TREE0_ORIGINAL | tree_control | training_reference_ecdf_normalized_component_score | 0.641142382092 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | tree_reference |
| TREE1_JOINT_APPEND | tree_control | training_reference_ecdf_normalized_component_score | 0.639899836420 | -0.001243 | 7/15 | 1/3 | 7/8/0 | -0.001269 | -0.001153 | -0.000333 | -0.001403 | tree_interaction_control |
| ENS_00 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649927529242 | NA | NA/15 | NA/3 | NA | +0.000000 | +0.000000 | +0.000000 | +0.000000 | authoritative reference |
| ENS_01 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649660839876 | -0.000267 | 7/15 | 1/3 | 7/8/0 | +0.000775 | -0.000156 | -0.002060 | -0.000527 | diagnostic_control_not_eligible |
| ENS_02 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649550078067 | -0.000377 | 5/15 | 0/3 | 4/10/1 | -0.000362 | -0.000415 | -0.000539 | -0.000261 | diagnostic_control_not_eligible |
| ENS_03 | ensemble | training_reference_step_ecdf_ensemble_average | 0.650281856774 | +0.000354 | 9/15 | 2/3 | 9/6/0 | +0.001468 | +0.000464 | +0.000173 | +0.000373 | diagnostic_control_not_eligible |
| ENS_04 | ensemble | training_reference_step_ecdf_ensemble_average | 0.650275895003 | +0.000348 | 6/15 | 3/3 | 6/9/0 | -0.000150 | +0.000021 | +0.000601 | +0.000102 | ensemble_route_not_passed |
| ENS_05 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649311793413 | -0.000616 | 5/15 | 0/3 | 5/10/0 | -0.000272 | -0.000491 | -0.001107 | -0.000351 | ensemble_route_not_passed |
| ENS_06 | ensemble | training_reference_step_ecdf_ensemble_average | 0.650533467444 | +0.000606 | 8/15 | 2/3 | 8/7/0 | +0.000332 | +0.000457 | +0.001010 | +0.000651 | ensemble_route_not_passed |
| ENS_07 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649485466118 | -0.000442 | 7/15 | 0/3 | 7/8/0 | -0.000194 | -0.000363 | -0.000670 | -0.000517 | ensemble_route_not_passed |
| ENS_08 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649308311473 | -0.000619 | 4/15 | 0/3 | 3/11/1 | -0.000841 | -0.000629 | -0.000707 | -0.000634 | ensemble_route_not_passed |
| ENS_09 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649326935286 | -0.000601 | 3/15 | 0/3 | 3/12/0 | -0.000463 | -0.000505 | -0.000307 | -0.000349 | ensemble_route_not_passed |
| ENS_10 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649594195809 | -0.000333 | 7/15 | 1/3 | 7/8/0 | -0.000078 | -0.000250 | -0.000693 | -0.000430 | ensemble_route_not_passed |
| ENS_TREE1 | ensemble | training_reference_step_ecdf_ensemble_average | 0.649252953317 | -0.000675 | 6/15 | 1/3 | 5/9/1 | +0.000433 | -0.000508 | -0.000307 | -0.000217 | ensemble_route_not_passed |

Ranker primary metric is raw standalone concordance as predeclared; normalized standalone primary is reported separately in `m21_ranker_cv_results.json`. Ensemble/tree primary metric uses training-reference step-ECDF normalization.

## 6. Representation diagnostics

- MCA: mean effective rank `40.000`, explained inertia mean `0.220340`, training residual reconstruction error mean `0.882983`.
- NMF: all folds converged `True`, mean iterations `181.33`, training reconstruction improvement mean `0.216716`.
- LCA: all folds converged `True`, mean iterations `110.33`, posterior entropy mean `0.076748`, empty profiles `0`.
- Masked reconstruction: all folds converged `True`, held-out model/marginal/conditional field-balanced log loss `0.463092` / `0.545306` / `0.482446`, improvement vs marginal `0.082214`; collapse-flagged folds `0`.
- Representation stability report `m21_representation_stability.json` includes fold-to-fold MCA coordinate/mass correlations, Hungarian NMF factor alignment, Hungarian LCA class alignment, latent distributions and four M21 representation stress shifts.

## 7. Bootstrap uncertainty and matched controls

Paired patient-level bootstrap B=2000, seed=3201, fixed OOF predictions, common patient weights across all 25 models and repeats; valid replicates `2000`, skipped `0`. Frequencies are not posterior probabilities.

| Comparison | Observed Δ | Bootstrap mean | SD | 95% CI | P(Δ>0) | Folds W/L/T |
|---|---:|---:|---:|---|---:|---|
| C04_JOINT_REPLACE − C00_CTRL_ORIGINAL | -0.006173786602 | -0.006274378058 | 0.003694093145 | [-0.013387927965, +0.001029645723] | 0.0460 | 4/11/0 |
| C05_JOINT_APPEND − C00_CTRL_ORIGINAL | +0.000925865056 | +0.000808715985 | 0.002831359258 | [-0.004824895999, +0.006306046268] | 0.6145 | 7/8/0 |
| C06_JOINT_NO_STAGE − C00_CTRL_ORIGINAL | -0.004854064169 | -0.004911368196 | 0.003498218450 | [-0.011613543659, +0.001891452508] | 0.0830 | 3/12/0 |
| C04_JOINT_REPLACE − C06_JOINT_NO_STAGE | -0.001319722433 | -0.001363009862 | 0.001230276089 | [-0.003800264839, +0.001008026085] | 0.1275 | 3/12/0 |
| C05_JOINT_APPEND − C01_CTRL_INDEPENDENT_CATEGORICAL | -0.005276567857 | -0.005346991928 | 0.003163368902 | [-0.011373208813, +0.000706396165] | 0.0405 | 4/11/0 |
| C07_MCA4_APPEND − C00_CTRL_ORIGINAL | -0.000215794339 | -0.000250516216 | 0.001079847836 | [-0.002325103217, +0.001764502044] | 0.4230 | 8/7/0 |
| C07_MCA4_APPEND − C01_CTRL_INDEPENDENT_CATEGORICAL | -0.006418227253 | -0.006406224130 | 0.003578178843 | [-0.013493987454, +0.000564037436] | 0.0365 | 4/11/0 |
| C07_MCA4_APPEND − C02_CTRL_SVD4 | +0.000518414683 | +0.000516130261 | 0.000937217392 | [-0.001339338564, +0.002383330429] | 0.7110 | 10/5/0 |
| C07_MCA4_APPEND − C03_CTRL_RANDOM4 | -0.001679576935 | -0.001707635769 | 0.001968831968 | [-0.005734582444, +0.002046212884] | 0.1885 | 4/9/2 |
| C08_NMF4_APPEND − C00_CTRL_ORIGINAL | -0.000944716342 | -0.000982414549 | 0.000877754427 | [-0.002716931059, +0.000744524119] | 0.1235 | 6/9/0 |
| C08_NMF4_APPEND − C01_CTRL_INDEPENDENT_CATEGORICAL | -0.007147149255 | -0.007138122463 | 0.003563298448 | [-0.014254289034, -0.000299626221] | 0.0215 | 4/11/0 |
| C08_NMF4_APPEND − C02_CTRL_SVD4 | -0.000210507319 | -0.000215768072 | 0.000576981284 | [-0.001348360186, +0.000899004117] | 0.3570 | 7/8/0 |
| C08_NMF4_APPEND − C03_CTRL_RANDOM4 | -0.002408498938 | -0.002439534102 | 0.001887064808 | [-0.006126971645, +0.001380974693] | 0.0995 | 5/10/0 |
| C09_LCA4_APPEND − C00_CTRL_ORIGINAL | -0.001009794876 | -0.001032923551 | 0.000528535766 | [-0.002064375364, -0.000056194663] | 0.0175 | 2/11/2 |
| C09_LCA4_APPEND − C01_CTRL_INDEPENDENT_CATEGORICAL | -0.007212227789 | -0.007188631465 | 0.003679933315 | [-0.014570252706, +0.000015671005] | 0.0260 | 4/11/0 |
| C09_LCA4_APPEND − C02_CTRL_SVD4 | -0.000275585853 | -0.000266277074 | 0.000570531973 | [-0.001370189617, +0.000891481058] | 0.3195 | 6/9/0 |
| C09_LCA4_APPEND − C03_CTRL_RANDOM4 | -0.002473577472 | -0.002490043104 | 0.001687728127 | [-0.005807564403, +0.000858284633] | 0.0685 | 3/12/0 |
| C10_MASKED4_APPEND − C00_CTRL_ORIGINAL | -0.000076671697 | -0.000084190355 | 0.000716466795 | [-0.001485302079, +0.001292214957] | 0.4415 | 5/9/1 |
| C10_MASKED4_APPEND − C01_CTRL_INDEPENDENT_CATEGORICAL | -0.006279104610 | -0.006239898269 | 0.003579871385 | [-0.013320256486, +0.000840029794] | 0.0420 | 5/10/0 |
| C10_MASKED4_APPEND − C02_CTRL_SVD4 | +0.000657537326 | +0.000682456122 | 0.000756360189 | [-0.000800259647, +0.002146048409] | 0.8090 | 9/6/0 |
| C10_MASKED4_APPEND − C03_CTRL_RANDOM4 | -0.001540454293 | -0.001541309908 | 0.001838726346 | [-0.005047175590, +0.002108918232] | 0.1935 | 4/11/0 |
| TREE1_JOINT_APPEND − TREE0_ORIGINAL | -0.001242545672 | -0.001232195647 | 0.002396001212 | [-0.005893366294, +0.003377384623] | 0.3105 | 7/8/0 |
| C01_CTRL_INDEPENDENT_CATEGORICAL − C00_CTRL_ORIGINAL | +0.006202432913 | +0.006155707914 | 0.003670744515 | [-0.001058262651, +0.013590261387] | 0.9520 | 10/5/0 |
| C02_CTRL_SVD4 − C00_CTRL_ORIGINAL | -0.000734209022 | -0.000766646477 | 0.000615894851 | [-0.001968469527, +0.000432380848] | 0.1060 | 8/7/0 |
| C03_CTRL_RANDOM4 − C00_CTRL_ORIGINAL | +0.001463782596 | +0.001457119553 | 0.001607847985 | [-0.001788648113, +0.004580984708] | 0.8190 | 11/4/0 |
| ENS_01 − ENS_00 | -0.000266689366 | -0.000290603447 | 0.001418058440 | [-0.003075810453, +0.002481903293] | 0.4140 | 7/8/0 |
| ENS_02 − ENS_00 | -0.000377451175 | -0.000389602552 | 0.000310208794 | [-0.000981945226, +0.000211521338] | 0.1075 | 4/10/1 |
| ENS_03 − ENS_00 | +0.000354327532 | +0.000360324308 | 0.000688785837 | [-0.000985207656, +0.001696738835] | 0.7075 | 9/6/0 |
| ENS_04 − ENS_00 | +0.000348365761 | +0.000322476421 | 0.001499007182 | [-0.002517788714, +0.003294264273] | 0.5850 | 6/9/0 |
| ENS_05 − ENS_00 | -0.000615735829 | -0.000644527981 | 0.001162077895 | [-0.002908167785, +0.001664437461] | 0.2935 | 5/10/0 |
| ENS_06 − ENS_00 | +0.000605938201 | +0.000603528860 | 0.001421251600 | [-0.002041100113, +0.003386631488] | 0.6595 | 8/7/0 |
| ENS_07 − ENS_00 | -0.000442063124 | -0.000448959936 | 0.000466993371 | [-0.001372910375, +0.000468517237] | 0.1630 | 7/8/0 |
| ENS_08 − ENS_00 | -0.000619217769 | -0.000631566186 | 0.000412804588 | [-0.001435741718, +0.000171450785] | 0.0580 | 3/11/1 |
| ENS_09 − ENS_00 | -0.000600593956 | -0.000609562978 | 0.000271048676 | [-0.001153370547, -0.000103275671] | 0.0090 | 3/12/0 |
| ENS_10 − ENS_00 | -0.000333333433 | -0.000326689237 | 0.000362499459 | [-0.001038224484, +0.000376166936] | 0.1905 | 7/8/0 |
| ENS_TREE1 − ENS_00 | -0.000674575925 | -0.000678172492 | 0.000984841150 | [-0.002671309705, +0.001256644640] | 0.2450 | 5/9/1 |

Matched-control contrasts for C07-C10 vs C01 independent categorical, C02 SVD4 and C03 random4 are in `m21_matched_control_comparisons.json`; controls are diagnostic-only and cannot be promoted automatically.

## 8. Robustness, schedule and representation stresses

All 25 models evaluated on all 30 scenarios (13 frozen robustness + 6 M12C feature-block + 7 schedule + 4 new M21 representation stresses) using clean-fitted states and unchanged outcomes. K03 reference under the four new M21 stresses was computed from the exactly parity-verified clean-fitted A/B/C00 ensemble. Worst-score deltas use candidate minimum scenario score minus reference minimum scenario score; worst paired scenario-specific deltas and mean scenario deltas are reported separately in `m21_robustness_results.json` and `m21_schedule_results.json`.

| Model | Worst frozen score Δ | Mean frozen Δ | Worst M12C block score Δ | Worst M21 stress score Δ | Mean M21 stress Δ | Worst schedule score Δ | Exact-invariant scenarios |
|---|---:|---:|---:|---:|---:|---:|---:|
| C00_CTRL_ORIGINAL | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/30 |
| C01_CTRL_INDEPENDENT_CATEGORICAL | +0.007567 | +0.006344 | +0.007567 | -0.001659 | +0.004519 | +0.006575 | 6/30 |
| C02_CTRL_SVD4 | -0.000379 | -0.000773 | -0.000379 | -0.000751 | -0.000832 | -0.000649 | 6/30 |
| C03_CTRL_RANDOM4 | +0.000958 | +0.001811 | +0.000958 | +0.001194 | +0.001642 | +0.001599 | 6/30 |
| C04_JOINT_REPLACE | -0.009562 | -0.007467 | -0.009562 | +0.003491 | -0.004342 | -0.006131 | 6/30 |
| C05_JOINT_APPEND | -0.001048 | +0.000262 | -0.001048 | -0.000363 | +0.000427 | +0.000959 | 6/30 |
| C06_JOINT_NO_STAGE | -0.008503 | -0.006115 | -0.008503 | +0.005247 | -0.003104 | -0.004623 | 6/30 |
| C07_MCA4_APPEND | +0.000282 | -0.000282 | +0.000282 | -0.001017 | -0.000512 | -0.000526 | 6/30 |
| C08_NMF4_APPEND | -0.000085 | -0.000691 | -0.000085 | -0.000486 | -0.000725 | -0.000754 | 6/30 |
| C09_LCA4_APPEND | -0.001054 | -0.000991 | -0.001054 | -0.000738 | -0.000745 | -0.001048 | 6/30 |
| C10_MASKED4_APPEND | +0.000696 | -0.000110 | +0.000696 | -0.000102 | -0.000018 | -0.000245 | 6/30 |
| TREE0_ORIGINAL | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 14/30 |
| TREE1_JOINT_APPEND | -0.001269 | -0.001153 | -0.001243 | -0.000333 | -0.001263 | -0.001403 | 14/30 |
| ENS_00 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | +0.000000 | 6/30 |
| ENS_01 | +0.000775 | -0.000156 | +0.000201 | -0.002060 | -0.000113 | -0.000527 | 6/30 |
| ENS_02 | -0.000362 | -0.000415 | -0.000355 | -0.000539 | -0.000310 | -0.000261 | 6/30 |
| ENS_03 | +0.001468 | +0.000464 | +0.000180 | +0.000173 | +0.000249 | +0.000373 | 6/30 |
| ENS_04 | -0.000150 | +0.000021 | +0.000513 | +0.000601 | -0.000079 | +0.000102 | 6/30 |
| ENS_05 | -0.000272 | -0.000491 | +0.000054 | -0.001107 | -0.000368 | -0.000351 | 6/30 |
| ENS_06 | +0.000332 | +0.000457 | +0.000715 | +0.001010 | +0.000260 | +0.000651 | 6/30 |
| ENS_07 | -0.000194 | -0.000363 | -0.000229 | -0.000670 | -0.000343 | -0.000517 | 6/30 |
| ENS_08 | -0.000841 | -0.000629 | -0.000253 | -0.000707 | -0.000337 | -0.000634 | 6/30 |
| ENS_09 | -0.000463 | -0.000505 | -0.000175 | -0.000307 | -0.000232 | -0.000349 | 6/30 |
| ENS_10 | -0.000078 | -0.000250 | -0.000154 | -0.000693 | -0.000280 | -0.000430 | 6/30 |
| ENS_TREE1 | +0.000433 | -0.000508 | -0.000874 | -0.000307 | -0.000405 | -0.000217 | 6/30 |

Exact-invariant scenarios are computed per model from prediction equality, never assumed from scenario labels. Existing 26 stresses do not alter the 19 baseline categorical fields; their representation invariance is explicit. New M21 stresses blank validation-only R/M/T/S source columns with valid missing semantics.

Accepted M8C clinical pseudo-domain diagnostics (ten overlapping registry proxy domains) and opposite-axis cross-domain pair behavior are reported descriptively in `m21_clinical_domain_diagnostics.json`; they are not trial populations and are not selection targets.

## 9. Decision-rule evaluation

### 9.1 Mechanism qualification (C04-C10 vs C00 raw standalone)

| Candidate | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Mean schedule Δ | Promising | Failed checks |
|---|---:|---:|---:|---:|---:|---:|---|---|
| C04_JOINT_REPLACE | -0.006173786602 | 4/15 | 0/3 | -0.009561637387 | -0.007467095781 | -0.006373117498 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, worst_frozen_score_delta_gate, mean_frozen_gate, mean_schedule_gate |
| C05_JOINT_APPEND | +0.000925865056 | 7/15 | 2/3 | -0.001047782219 | +0.000262197298 | +0.000628496293 | False | clean_delta_gate, nonnegative_fold_gate |
| C06_JOINT_NO_STAGE | -0.004854064169 | 3/15 | 0/3 | -0.008502688933 | -0.006115204241 | -0.005074877482 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, worst_frozen_score_delta_gate, mean_frozen_gate, mean_schedule_gate |
| C07_MCA4_APPEND | -0.000215794339 | 8/15 | 1/3 | +0.000282445830 | -0.000282476534 | -0.000233475167 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, positive_vs_CTRL_RANDOM4_gate |
| C08_NMF4_APPEND | -0.000944716342 | 6/15 | 0/3 | -0.000084969395 | -0.000691019301 | -0.000570167482 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, positive_vs_CTRL_SVD4_gate, positive_vs_CTRL_RANDOM4_gate |
| C09_LCA4_APPEND | -0.001009794876 | 4/15 | 0/3 | -0.001054028846 | -0.000991401087 | -0.000861177749 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, positive_vs_CTRL_SVD4_gate, positive_vs_CTRL_RANDOM4_gate |
| C10_MASKED4_APPEND | -0.000076671697 | 6/15 | 1/3 | +0.000696122693 | -0.000110031525 | -0.000212454839 | False | clean_delta_gate, nonnegative_fold_gate, positive_repeat_gate, positive_vs_CTRL_RANDOM4_gate |

### 9.2 Original H2 targeted scientific assessment (C04 vs C00)

- Overall raw standalone Δ `-0.006173786602` (gate >= `+0.001`): **False**.
- Within-supported-initial-stage aggregate pair concordance Δ `-0.007922545076` (gate >= `+0.003` without reducing overall): **False**.
- Targeted H2 scientific assessment passed: **False**.

### 9.3 Ensemble qualification (eligible ENS_04-ENS_10, ENS_TREE1 vs ENS_00)

| Ensemble | Clean Δ | Nonneg folds | Pos repeats | Worst frozen score Δ | Mean frozen Δ | Worst M21 stress Δ | Worst schedule score Δ | Mean schedule Δ | Route A | Route B | Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| ENS_04 | +0.000348365761 | 6/15 | 3/3 | -0.000150066900 | +0.000021105185 | +0.000601042533 | +0.000101549648 | +0.000227321050 | False | False | False |
| ENS_05 | -0.000615735829 | 5/15 | 0/3 | -0.000271557760 | -0.000491488271 | -0.001107055919 | -0.000350989109 | -0.000369520283 | False | False | False |
| ENS_06 | +0.000605938201 | 8/15 | 2/3 | +0.000331791800 | +0.000457193440 | +0.001010173483 | +0.000651135881 | +0.000659987179 | False | False | False |
| ENS_07 | -0.000442063124 | 7/15 | 0/3 | -0.000194366614 | -0.000363009843 | -0.000670028119 | -0.000517244014 | -0.000435433201 | False | False | False |
| ENS_08 | -0.000619217769 | 4/15 | 0/3 | -0.000840951889 | -0.000628777615 | -0.000706896296 | -0.000634412782 | -0.000501384531 | False | False | False |
| ENS_09 | -0.000600593956 | 3/15 | 0/3 | -0.000463148213 | -0.000505348398 | -0.000307480633 | -0.000348827937 | -0.000407889207 | False | False | False |
| ENS_10 | -0.000333333433 | 7/15 | 1/3 | -0.000078256178 | -0.000250342980 | -0.000693355447 | -0.000430169337 | -0.000254504672 | False | False | False |
| ENS_TREE1 | -0.000674575925 | 6/15 | 1/3 | +0.000432922129 | -0.000508273405 | -0.000307386816 | -0.000217289900 | -0.000398713931 | False | False | False |

**Principal status:** `M21_NEGATIVE_SCREENING_RESULT`. No status authorizes automatic deployment, submission or promotion.

## 10. Resources, limitations and next action

- Measured campaign context: prepare `60.71` s; representation verification `3.04` s; fold execution `266.10` s; first complete outer fold `17.71` s; full runtime/report-build/resource measurements are in `m21_runtime_resources.json`.
- CPU-only; one worker; BLAS/OpenMP threads capped; private ignored checkpoints under `artifacts/m21/`; committed reports aggregate-only with no patient identifiers or rare patient-level combinations.
- Limitations: post-hoc exploratory family panel; adaptive development reuse across M1-M20; fixed-OOF bootstrap excludes refitting and selection uncertainty; repeated folds are not independent; no trial-domain or trial outcomes; no independent confirmation remains after K04; multiple comparisons are disclosed; no causal or clinical claim; MCA linear projection may primarily alter effective regularization; NMF/LCA/masked latent dimensions are mathematical summaries only.
- Recommended next action: Architect review and separate Owner authorization. If negative, do not search dimensions/seeds/weights or expand the panel; await separate authorization for any future H3/H4/H5 milestone.

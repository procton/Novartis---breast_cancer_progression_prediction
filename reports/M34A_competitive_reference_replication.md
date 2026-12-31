# M34A — Faithful Competitive Reference Replication

**Final principal status:** `M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION`
**Starting checkpoint:** `d4d9dc64b397cf40399ffead9639bbab3266dae5`
**Config SHA-256:** `2b36108ddc09daa1b114aa4d4306ce353843b5069571f218b00ba741d1b198c0`
**Implementation combined SHA-256:** `322c0df661ed7b5e90ac98ab9ebd06584b6b6550d155b28c2121bd17cc6c1cb9`
**Reference notebook:** `other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb` (SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`, 344,015 bytes)
**Purpose:** M34A is a compliance-gated faithful reproduction audit and readiness milestone, not a new model-development campaign. K07 was NOT generated because mandatory compliance and dependency/asset requirements are unresolved.

## Executive completion answers (required questions 1–20)

- **1. Was the exact 0.74 reference identified?** Yes locally: `other/novartis-bc-day-99-no-test-row-fits-lb-0-74.ipynb` matches M31A/M32A expected SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c` and title/author metadata. Owner-stated Kaggle version 6 is not independently network-verified and local metadata has no explicit version field; no substitution was made.
- **2. Which original version and checksum were verified?** Local snapshot SHA-256 `930bd134cbded6b6e46cd2e39b891435456f1fe4d89cac853a63d7f7378e563c`, size 344,015 bytes, nbformat 4.5, 42 cells (30 code/12 Markdown), 3,456 code lines; recorded papermill runtime 2530.613 s (42.18 min), CPU/internet-off, Python 3.13.18. Owner-reported version 6 and runtime 42m32s are recorded; no network/Kaggle call was made.
- **3. Which components are scientifically identical?** The static source audit preserves the complete original architecture without clean-room substitution: seven-ranker study blend, six-member probit ensemble, kernel K/W blocks, CatBoost models, TabPFN P block specifications, SurvivalPFN trial branch, RMST12 progression-free-time head, fixed SHARES/RESOLVED/CORE_WEIGHTS/G_STEP constants, study-specific routing, and the exact final capped/median adjustment formulas. Deterministic math reproductions match independent synthetic oracles; no scientific behavior was silently changed.
- **4. Which components differ and why?** No K07 notebook was generated and no scientific deviations were applied. Only potential technical adaptations and required scientific deviations are catalogued in `reports/m34a_scientific_deviations.json`; any removal/substitution of unresolved public-score, linked/masked, TabPFN/SurvivalPFN or transductive operations would be a scientific deviation requiring Architect review and is NOT applied.
- **5. Which components were actually executed?** Only deterministic pure-math reproduction functions on synthetic fixtures (rank/probit transforms, PairEngine, martingale/KM/RMST target formulas, signed blend arithmetic, final adjustment formulas, cohort-dependence probe) and AST/config static audits. No third-party notebook was imported/executed; no model was trained; no real patient data or full-data fit was used; no Torch/Kaggle execution occurred.
- **6. Which components remain unverified?** Feature-table numerical execution on synthetic/placeholder data; every fitted model branch (XGBoost, CatBoost, scikit-learn, polynomial/RBF/additive kernels, probit members, interval hazard, survival tree, PFT regressors); TabPFN P block; SurvivalPFN inference; full study_predictions/submission parity. Native/isolated environments differ in Python/NumPy/SciPy/sklearn versions, so parity is not claimed.
- **7. Are all required pretrained assets available?** No. Local verified ignored SurvivalPFN v0.1 checkpoint exists (`survivalpfn_v0.1.pt`, 75,435,990 bytes, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`) with local upstream clone commit `cbf857878f4bed0116d6a724282fdcad52662ffd`; tabpfn package, offline wheel files, and both TabPFN v2 classifier/regressor checkpoints are absent.
- **8. Are their licenses and competition use established?** No. Notebook source embeds Apache-2.0 and attribution, and SurvivalPFN code/checkpoint are Apache-2.0 (M8A/M32A; packed Kaggle dataset license not independently verified). TabPFN v2 weights are Prior Labs License 1.1 with additional attribution/naming obligations; exact Kaggle asset identity and competition/redistribution compatibility remain unresolved and no license was accepted.
- **9. Can native Kaggle base libraries remain unchanged?** Yes as a design constraint: no base Kaggle library upgrade/downgrade/reinstall/shadow is permitted. Observed native CPU environment has Python 3.13.18, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, CatBoost 1.2.10, PyTorch 2.11.0+cpu; `tabpfn` and `survivalpfn` are absent. Exact reproduction cannot run natively without resolving those packages/assets; no modification was made.
- **10. Are any additional Owner authorizations required?** Yes. Explicit Architect/Owner compliance rulings for fixed public-board coefficients and the live public-score trial solver; POLICY B/D exception and Owner authorization for pinned TabPFN/SurvivalPFN packages/assets and licenses; decisions on masked-code, PriorMED linked/P3 temporal and transductive cohort behavior; and separate release authorization before any K07 generation. Proposed exact exception text is in the dependency/asset reports.
- **11. Does the complete original ensemble remain intact?** The source audit keeps all 7 component families and all discovered branches in the architecture matrix (including K/W/P blocks, Probit, hazard, PFT, study-specific branches, fixed weights and final adjustment). K07 was not generated; no component was substituted or dropped, and TabPFN/SurvivalPFN remain required blockers.
- **12. Has study-specific ranking been preserved?** Yes in the static source trace: test rows are grouped by `STUDYTYPE` {1:trial,2:registry}; ranking, probit/rank normalization, component construction, study-specific ensemble weights and final adjustment are separate per study. `STUDYTYPE` is routing metadata, not a predictor. This scope was explicitly required by M34A and remains subject to compliance/production review; no trial outcomes exist locally.
- **13. Has the original final adjustment been preserved?** Yes. Source definitions verified: `g = scores_of(stages['G'])`; `time_rank = z['Free time']`; `rank01(x)=rankdata(x)/max(len(x),1)`; registry `shift=0.12*clip(time_rank-g,-0.75,0.75)`; trial `previous=scores_of(stages['v17'])`, `middle=median(g,previous,time_rank)`, `shift=0.22*clip(middle-g,-0.50,0.50)`; final output `rank01(g+shift)`; `v17` registry equals `v15`, trial equals `rank01(s+0.55*clip(s-b,-0.40,0.40))` with `s=scores_of(v15)`, `b=z['blend']`. Synthetic parity max error `1.110e-15`.
- **14. What numerical parity was established?** Deterministic synthetic checks: `deterministic_math_all_checks_passed=True`, `max_abs_numeric_error=1.110e-15`, source constant checks all pass `True`, cohort-dependence probe order changed `True` (max rank01 diff `0.250000`, Spearman `0.800000`). No model-branch/feature numerical parity is claimed; full-parity status is BLOCKED.
- **15. Is K07 ready for manual Kaggle execution?** No. `k07_generated=false`, `k07_ready_for_manual_execution=false`; notebook release registry was not modified. Status is blocked by unresolved compliance and unavailable/license-blocked external assets/runtime.
- **16. What exact Kaggle settings and attached assets are needed?** Conditionally: CPU accelerator none, Internet disabled, Kaggle Install dependencies completely empty, native libraries preserved; attach competition data, `leoprovorov/survivalpfn-v01-offline`, `prvsiyan/tabpfn-offline-wheels`, and `prior-labsai/tabpfn-v2-models/Other/default/1`; exact filenames/versions/sizes/SHA-256 and license clearance must be documented before any notebook is generated. Current exact requirements are in `reports/m34a_manual_kaggle_instructions.md`.
- **17. What are the remaining risks?** Unresolved public-board-derived coefficients/live trial optimizer; runtime pip policy conflict; TabPFN Prior Labs License and missing checkpoints/wheels; SurvivalPFN non-native package/external authorization; masked opaque code and linked PriorMED/P3 temporal issues; transductive cohort dependence; native-vs-local library version differences; no trial outcomes/local trial validation; public 0.74 cannot be claimed reproduced; dead test-row student code must remain disabled.
- **18. What are the test results and resource measurements?** M34A focused tests and full regression are recorded in the completion response and runtime report; CPU-only, no installs/downloads/Torch execution. Resource metrics are in `reports/m34a_runtime_resources.json` and summarized below.
- **19. What is the final scientific status?** `M34A_BLOCKED_COMPLIANCE_OR_AUTHORIZATION` — compliance/authorization blocked, with an additional unresolved asset/runtime blocker; exact K07 not qualified.
- **20. What are the initial and final Git SHAs and push status?** Starting checkpoint `d4d9dc64b397cf40399ffead9639bbab3266dae5`; final commit/push status is recorded in the completion response after normal non-force push to private `origin/master`.

## Stage A — Reference identity and complete source audit

- Identity verified against M31A/M32A inventory expected SHA: `True`; expected size match: `True`; untracked/reference-only: `True`; source not modified: `True`; not executed/imported: `True`.
- Structure: 42 cells = 30 code + 12 Markdown; 3456 code lines; combined code-source SHA-256 `811c0f57e5c9acefd1f6ce24f5a27ecccac7fbbed726ed53d626bd539f45451c`.
- Kaggle metadata: accelerator `none`, internet `False`, GPU `False`, language Python `3.13.18`, dataSources [{'sourceType': 'competition', 'sourceId': 176269}, {'sourceType': 'datasetVersion', 'sourceId': 24499703}, {'sourceType': 'datasetVersion', 'sourceId': 24441768}, {'sourceType': 'modelInstanceVersion', 'sourceId': 617924}].
- Saved outputs are aggregate-only in the snapshot (`outputs_aggregate_only=True`); no patient IDs or hidden-test evidence were found in saved outputs.
- Traceability matrix: 89 source operations across all 30 code cells; classifications: COMPLIANCE_REVIEW_REQUIRED=31, EXACT_PRESERVED=50, TECHNICAL_ADAPTATION_ONLY=1, UNAVAILABLE_DEPENDENCY=7.
- Execution graph: 52 nodes, 71 edges; dead/unreachable nodes explicitly isolated: CELL-0, DEAD-H081, DEAD-PRIOR, DEAD-STACK.
- Model inventory: 43 rows covering panel/trio/probit/hazard/study/PFT/K/W/P/TabPFN/SurvivalPFN/trial-rule branches.
- Key extracted constants verified against locked contracts: SHARES, RESOLVED, CORE_WEIGHTS, G_STEP, WEIGHTS/FREE_TIME, L26 headers/priors/mix, 140 PROBIT_COLUMNS and 31 TIME_COLUMNS.

## Stage B — Compliance and provenance

- Material unresolved compliance blocker: `True`; finding IDs: C01, C02, C03, C04, C05, C06, C07, C08, C11, C14.
- Legitimate reuse distinction: published model architecture and public Apache-2.0 notebook code are identified with attribution; fixed published coefficients are documented separately; TabPFN/SurvivalPFN assets are separate from Apache-2.0 source; public-score-based trial solver and leaderboard priors are isolated as unresolved compliance, not adopted as new optimization.
- Static safety scan found no direct network calls, no credential/secret patterns, no dynamic `exec/eval`; it detected runtime `pip install` in cell 23 and submission temp CSV writes in cell 40. No third-party notebook execution occurred.

| Finding | Severity | Status | Title |
|---|---|---|---|
| `C01` | HIGH | `UNRESOLVED_REQUIRES_ARCHITECT_OWNER_REVIEW` | Fixed published public-board-derived coefficients and shares |
| `C02` | BLOCKING | `UNRESOLVED_MATERIAL_COMPLIANCE_ESCALATION` | Live trial public-score weight solver and public leaderboard priors |
| `C03` | BLOCKING | `UNRESOLVED_MATERIAL_COMPLIANCE_ESCALATION` | Runtime pip installation from offline wheelhouse |
| `C04` | BLOCKING | `BLOCKED_LICENSE_AND_ASSET_CLEARANCE` | TabPFN v2 package, offline wheels, and classifier/regressor checkpoints |
| `C05` | HIGH | `EXTERNAL_AUTHORIZATION_UNRESOLVED` | SurvivalPFN v0.1 external package, code import and checkpoint |
| `C06` | HIGH | `UNRESOLVED_REQUIRES_ARCHITECT_REVIEW` | Masked-code and opaque field use |
| `C07` | HIGH | `UNRESOLVED_REQUIRES_ARCHITECT_REVIEW` | PriorMED linked fields and missing fail-closed Day-99 temporal validator |
| `C08` | HIGH | `DOCUMENTED_COHORT_DEPENDENCE_REQUIRES_COMPLIANCE_REVIEW` | Transductive within-study ranking, probit transforms and test-cohort percentiles |
| `C09` | MEDIUM | `ISOLATED_DEAD_SOURCE_MUST_REMAIN_DISABLED` | Dead test-row fitting students h081_* and prior_records |
| `C10` | MEDIUM | `AUTHORIZED_FOR_M34A_REPRODUCTION_REVIEW_REQUIRED` | Study-specific routing and separate model/weight branches |
| `C11` | HIGH | `EXTERNAL_CHECKPOINT_INTEGRITY_REVIEW_REQUIRED` | Untrusted serialization and runtime external code loading |
| `C12` | LOW | `NON_PREDICTIVE_DIAGNOSTIC_REVIEW` | Public leaderboard diagnostic figure and published score narrative |
| `C13` | INFO | `STATIC_PASS` | Submission contract validation |
| `C14` | MEDIUM | `LICENSE_AND_ATTRIBUTION_REVIEW_REQUIRED` | Apache-2.0 notebook source vs external weights and dataset resources |
| `C15` | INFO | `POLICY_BOUNDARY_DOCUMENTED` | Full-data training only inside manually executed K07 if qualified |
| `C16` | INFO | `STATIC_PASS_WITH_FINDINGS` | Static safety scan: network, credentials, filesystem, dynamic execution |

## Stage C — Dependency and external-asset qualification

| Dependency | Native Kaggle observed | Local main | M8A isolated | M8B isolated | Decision |
|---|---|---|---|---|---|
| Python | 3.13.18 | 3.13.7 | 3.13.7 | 3.12.12 | PRESERVE_NATIVE |
| numpy | 2.1.3 | 2.5.5 | 2.5.5 | 2.5.5 | PRESERVE_NATIVE |
| pandas | 2.3.3 | 2.3.3 | 2.3.3 | 2.3.3 | PRESERVE_NATIVE |
| scipy | 1.16.3 | 1.18.1 | 1.18.1 | 1.18.1 | PRESERVE_NATIVE |
| scikit-learn | 1.6.1 | None | 1.8.0 | 1.9.1 | PRESERVE_NATIVE |
| xgboost | 3.4.1 | 3.5.0 (distribution xgboost-cpu) | None | None | PRESERVE_NATIVE |
| catboost | 1.2.10 | None | None | 1.2.10 | PRESERVE_NATIVE |
| torch | 2.11.0+cpu | None | 2.16.0+cpu | None | PRESERVE_NATIVE_LOCAL_EXECUTION_PENDING |
| tabpfn | ABSENT | None | None | None | BLOCKED_POLICY_B_D_AND_RUNTIME |
| survivalpfn | ABSENT | None | 0.1.0 | None | BLOCKED_POLICY_B_D_AND_EXTERNAL_AUTH |
| matplotlib | EXPECTED_NATIVE | 3.11.2 | None | None | PRESERVE_OR_OMIT_DIAGNOSTIC |
| IPython | EXPECTED_NATIVE_NOTEBOOK_RUNTIME | None | None | None | PRESERVE_OR_OMIT_DISPLAY |
| lifelines | PRESENT_NATIVE_OBSERVED | 0.30.3 | 0.30.3 | None | NO_DIRECT_USE |
| offline TabPFN wheelhouse | NOT_ATTACHED_IN_OBSERVATION | NOT_PRESENT | NOT_PRESENT | NOT_PRESENT | BLOCKED_AND_RUNTIME_PIP_PROHIBITED |
| offline SurvivalPFN dataset | NOT_ATTACHED_IN_OBSERVATION | checkpoint present ignored | editable source package present | checkpoint local only | EXTERNAL_ASSET_AUTHORIZATION_REQUIRED |

- Native Kaggle base libraries remain unchanged: no upgrades/downgrades/reinstalls/shadowing; Install dependencies must stay empty. Exact source cannot run on native CPU alone because `tabpfn` and `survivalpfn` are absent and runtime pip/wheelhouse is prohibited.
- Proposed narrow exception `M34A-EX-01` is recorded as `PROPOSED_NOT_GRANTED_NOT_APPLIED`: only explicit Owner/Architect approval for exact pinned offline assets/packages under POLICY B/D, hashes/licensing verified, no base-library modification and no runtime pip if possible; not applied.

| Asset | Local present | License / status | Status |
|---|---|---|---|
| `competition_data` | True | competition data; data competition-use only; Owner private repo scope confirmed | AUTHORIZED_EXISTING_COMPETITION_DATA |
| `survivalpfn_v0_1_offline` | True | Apache-2.0 (verified M8A/M32A) | LOCAL_CHECKPOINT_SHA_VERIFIED_NON_NATIVE_PACKAGE_AND_EXTERNAL_AUTH_PENDING |
| `tabpfn_offline_wheels` | False | UNAVAILABLE_AND_RUNTIME_PIP_POLICY_CONFLICT | UNAVAILABLE_AND_RUNTIME_PIP_POLICY_CONFLICT |
| `tabpfn_v2_models` | False | Prior Labs License 1.1 (Apache-2.0 derivative with additional attribution/naming obligations); HF tag other | BLOCKED_LICENSE_AND_ASSET_CLEARANCE |

## Stage D — Faithful architecture and verified formulas

- Original pipeline preserved in audit: seven-ranker study blend (`SHARES`), probit six-member ensemble, interval hazard, Cox trio, Day100/trial SurvivalPFN, clinical pairs, study model, kernel K/W blocks, TabPFN v2 P block, PFT RMST12, published coefficient stages, trial live solver, trial checks, G step and final adjustment.
- Training population in source: all 1,146 labeled registry training patients (`train.csv`), no trial labels; full-data training is permitted only inside a qualified manual Kaggle K07 run and was not performed locally.
- `STUDYTYPE` is routing only (never a predictor); studies are ranked separately; study-specific branches and intermediate rankings are preserved statically.
- Final adjustment definitions and exact formulas match the prompt and source; deterministic synthetic parity passed (see `reports/m34a_numerical_parity.json`).
- No K06 merge, no alternative model substitution, no weight optimization, no leaderboard probing, no hidden-label reconstruction.

## Stage E — Numerical parity and execution status

- Overall reproduction parity status: `BLOCKED` — Deterministic contracts achieve parity, but full reference pipeline requires blocked TabPFN/SurvivalPFN assets plus unresolved compliance clearances; no model branch parity is claimed.
- Deterministic math all checks passed: `True`; max abs numeric error `1.110e-15`; source constant parity `True`.
- Cohort-composition probe: {'synthetic_only': True, 'n_shared_patients': 4, 'n_added_patients': 2, 'max_abs_final_rank01_difference_shared': 0.25, 'max_abs_rank_position_change_shared': 1.0, 'spearman_shared_full_vs_subset': 0.7999999999999999, 'order_changed_shared': True, 'interpretation': 'Within-batch rank/probit transformations are transductive: adding patients changes component rank scales and can change final ordering of unchanged patients; this is documented behavior, not automatically rejected for M34A.'}

| Branch | Status | Executed | Evidence |
|---|---|---|---|
| `deterministic_math_rank_probit_pair_rmst_final_adjustment` | `EXACT_PARITY` | True | synthetic deterministic parity checks passed |
| `source_constant_and_weight_tables` | `EXACT_PARITY` | True | AST literal extraction matches locked contracts |
| `feature_engineering_tables` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | source preserved; synthetic table construction not executed |
| `ForkClinical_clinical_panel` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | native XGBoost/CatBoost/sklearn available but no training executed |
| `ClinicalTrio` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | native CatBoost/XGBoost/sklearn available but no training executed |
| `ProbitEnsemble` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | depends on torch/CatBoost/sklearn and repeated bagging; no training executed |
| `IntervalHazard_BaggedHazard` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | CatBoost native observed; no training executed |
| `StudyEnsemble_study_model` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | native branches present; study-specific trial branch includes SurvivalPFN |
| `K_W_kernel_and_tree_blocks` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | CatBoost/XGBoost/sklearn/NumPy/SciPy; no training executed |
| `P_TabPFN_v2_block` | `BLOCKED` | False | tabpfn package/wheels/checkpoints unavailable locally and not native; Prior Labs License 1.1 unresolved |
| `SurvivalPFN_v01_trial_Day100` | `BLOCKED` | False | checkpoint SHA verified Apache-2.0 locally but survivalpfn package non-native and external-model authorization unresolved; no torch execution performed |
| `ProgressionFreeTime_RMST12` | `SOURCE_PRESERVED_EXECUTION_PENDING` | False | RMST target formula synthetically verified; sklearn regressor fitting not executed |
| `stacked_public_stages_trial_solver` | `BLOCKED` | False | public-board weights/trial solver compliance unresolved; no execution |
| `full_study_predictions_and_submission` | `BLOCKED` | False | requires P block/TabPFN plus SurvivalPFN and unresolved compliance clearances |

## Stage F — K07 reproduction notebook decision

- `k07_generated=False`, `k07_ready_for_manual_execution=False`, release registry updated `False`.
- Why not generated: exact notebook requires TabPFN P block (package/wheels/checkpoints missing and Prior Labs License unresolved), SurvivalPFN non-native package/external authorization, runtime pip install prohibited, and public-score/masked/temporal/transductive compliance rulings unresolved. Exact reproduction cannot be claimed with substitutions/drops.
- Manual Kaggle instructions, exact conditional settings, asset requirements and proposed exception text are in `reports/m34a_manual_kaggle_instructions.md`; no notebook or submission was produced.

## Verification, limitations and next step

- Evidence paths: `reports/m34a_reference_identity.json`, `reports/m34a_source_traceability.csv`, `reports/m34a_execution_graph.json`, `reports/m34a_compliance_assessment.json`, `reports/m34a_dependency_manifest.json`, `reports/m34a_external_asset_inventory.json`, `reports/m34a_model_inventory.csv`, `reports/m34a_scientific_deviations.json`, `reports/m34a_numerical_parity.json`, `reports/m34a_runtime_resources.json`, `reports/m34a_replication_decision.json`, `reports/m34a_manual_kaggle_instructions.md`.
- Limitations: static audit only for third-party source; no model training or full-data fit; no trial outcomes; local library versions differ from observed Kaggle; TabPFN attachment metadata absent; SurvivalPFN packed dataset license unverified; public 0.74 is reference-reported and not reproduced. Negative or unverified components are not claimed as parity/success.
- Recommended next step: Architect review of M34A report and compliance/dependency blocker register. Owner supplies exact pinned TabPFN/SurvivalPFN asset metadata and license/competition rulings, and decides whether published fixed coefficients/live solver can be reproduced under competition/project rules. Only then authorize M34B/K07 generation; stop after M34A.

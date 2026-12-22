# Architecture — local-first landmark survival ranking

## Local-First, GPU-Enabled Development (mandatory)

Local CPU and memory constraints apply to local execution only. They must not prevent investigation of promising advanced architectures that can run on Kaggle GPUs.

Maintain configurable CPU/GPU backends where applicable. Use reduced-cost local configurations for preliminary verification and full-capacity configurations for authorized Kaggle execution.

The local repository remains the single source of truth. Do not generate any Kaggle notebook during M2.

Local M2 data intelligence gates advanced feature/model work: preliminary candidate spaces (`F_SHARED`, `F_REGISTRY`, `F_HARMONIZED`) and structural domain incompatibilities are recorded in `reports/m2_feature_space_manifest.json`; advanced architectures, including GPU-capable candidates, may be investigated later within configurable backends but require authorized Kaggle execution for full-capacity runs and notebook generation only on explicit approval.

## Validation infrastructure (implemented in M3)

The model-agnostic validation layer lives in `src/novartis_pfs/validation/` and is driven by frozen `configs/m3_validation.json`:

- `metric.py`: official domain-stratified Harrell C-index via pinned `lifelines==0.30.3` (`pandas==2.3.3`, `numpy==2.5.5`, `scipy==1.18.1`), independent transparent O(n²) pairwise oracle, comparable-pair diagnostics, ID alignment, direction/landmark contracts. Official combined scoring fails explicitly when either study stratum is missing or lacks comparable pairs; local registry scoring is separate and never labeled combined/trial score.
- `splits.py`: frozen 172-patient confirmation partition (seed 2030; 974 development) and repeated nested CV on development (5 outer folds × seeds 2027/2028/2029 × 3 inner folds; event × five observed-time strata with non-integer boundaries and explicit event-only fallback if sparse). Patient-level membership is recomputed locally; only aggregate metadata, raw-file SHA-256 and split fingerprints are committed (`reports/m3_fold_manifest.json`, `reports/m3_fold_balance.csv`, `reports/m3_confirmation_partition_summary.json`).
- `aggregation.py`: repeat/fold summary and paired candidate-champion fold deltas; primary metric is mean over repeats of per-repeat mean outer-fold registry C-index; pair-count-weighted within-fold sensitivity; no pooled global OOF C-index; repeated folds treated as dependent with predeclared paired patient-level bootstrap protocol.
- `isolation.py`: reusable fold-isolation and leakage guards for all data-dependent preprocessing, feature selection, tuning, early stopping, representation learning and ensemble weights; forbidden predictors `USUBJID`, `STUDYTYPE`, `PROGRESS`, `PROGRESSDAY`.
- `robustness.py`: predeclared outcome-independent registry stress scenarios S01–S06 (structural ECG masking, seeded observation thinning, acquisition-proxy sensitivity, unsupported/unseen handling, modality dropout, subgroup support diagnostics); all reuse frozen folds and never estimate parameters from outcomes or synthetic test placeholders.
- `feature_spaces_m3.py`: refines preliminary candidate spaces into F_SHARED_CORE, F_SHARED_EXTENDED, F_REGISTRY and F_HARMONIZED while preserving the M2 manifest.
- `verification.py` / `m3_runner.py`: deterministic metric verification and reproducible report/evidence generation via `novartis-pfs m3-freeze` or `scripts/run_m3_freeze.py`. Full protocol details are in `docs/VALIDATION.md`.

## Modeling and feature factory (implemented in M4)

The baseline pipeline lives in `src/novartis_pfs/features/` and `src/novartis_pfs/modeling/` with authoritative configuration `configs/m4_baselines.json`:

- `features/factory.py`: deterministic one-row-per-patient validated left-join feature factory producing `F_CLINICAL_BASELINE` (23 raw features) and `F_SHARED_CORE_V1` (68 raw features: clinical baseline + 45 longitudinal baseline/latest/valid-change features; excludes QRSINTERV/PRINTERV and acquisition proxies). Returns physically separate `FeatureDataset` (X, targets, alignment IDs, metadata) plus documented feature manifest.
- `modeling/types.py`: separated `SurvivalTargets`, `PatientAlignment`, `StudyMetadata`, `FeatureDataset`, `FoldPartition` and strict split helpers; no identifiers/targets/metadata in X.
- `modeling/preprocessing.py`: `ClinicalPreprocessor` (training-only median imputation, categorical encoding with deterministic unseen/missing handling, constant/low-support/duplicate/linearly-dependent filtering, scaling) and `GuardedClinicalPreprocessor` using `FoldIsolationGuard`/`FoldSafeTransformer`.
- `modeling/models.py`: constant-risk, lifelines Cox ridge/elastic-net (Efron partial likelihood, Breslow baseline, convergence checks; retained for M4/M5 research/evidence), and XGBoost CPU native `survival:cox` (signed labels negative=censored, fixed boosting budget, hazard-ratio-scale predictions); backends configurable for future GPU-capable work. `modeling/cox_numpy.py` provides the authoritative pure NumPy/SciPy Efron Ridge Cox solver for K01 (`fit_ridge_cox_numpy`, L2 penalizer=0.1/l1_ratio=0.0, Newton-Raphson convergence, covariate standardization/centering, partial-hazard prediction), removing lifelines/autograd-gamma from Kaggle deployment.
- `modeling/contracts.py`, `bootstrap.py`, `perturbations.py`, `m4_runner.py`: frozen M3 manifest validation, paired patient-level bootstrap, deterministic S01/S02/S04/S05 perturbations, development-only S06 subgroup support, checkpointed resumable nested campaign and aggregate report generation (`novartis-pfs m4-campaign` / `scripts/run_m4_campaign.py`). Patient-level OOF predictions, checkpoints and fitted artifacts remain under ignored `artifacts/m4/`.

## M5 feature factory, missingness policies and staged campaign

M5 extends the M4 pipeline without changing verified M4 code/artifacts, using authoritative configuration `configs/m5_feature_engineering.json`:

- `features/m5_factory.py`: modular deterministic versioned feature factory with independently activatable blocks: `clinical_baseline` (exact M4 23-feature reuse), `clinical_enhancements`, `ecog`, `vitals`, `qs1`, `qs2`, `ecg` (shared, no QRS/PR), `prior_med`, `prior_rad`, `prior_sur`, `safety`, `medical_history`, `concomitant_med`, and explicit `acquisition` availability/conflict diagnostics. Legacy `F_CLINICAL_BASELINE`/`F_SHARED_CORE_V1` spaces reproduce M4 raw matrices exactly; M5 versioned spaces are `F_CLINICAL_V2` (27 raw), `F_LONGITUDINAL_VALUE_V2` (106), `F_PRIOR_HISTORY_V1` (67), `F_SAFETY_HISTORY_V1` (47), `F_SHARED_TRANSFER_V2` (146; restricted transfer-oriented), and `F_ACQUISITION_EXTENDED_V1` (211; explicit acquisition-sensitive diagnostic). Every one of 211 features records source table/columns, temporal eligibility (≤Day 99), semantics/direction, missingness handling, support requirements, duplicate/conflict policy, cross-domain applicability, acquisition-proxy classification, and version. Prior-history features implement M2 conflict-aware candidate-key endpoint rules; prior-table record absence stays missing, never confirmed absence. Main-table safety/MH/CM compact summaries and acquisition block features are explicitly tagged acquisition-sensitive and excluded from restricted transfer spaces.
- `modeling/preprocessing_m5.py`: versioned missingness policies `m4_compatible` (exact M4 encoding), `clinical_value_focused` (no generic longitudinal numeric missingness indicators; baseline clinical blocks may retain them; non-baseline categorical missing/unseen represented by an explicit documented fold-local categorical level; no derived acquisition aggregates), and `acquisition_aware` (explicitly identified: all raw missing indicators plus aggregate raw missing count/fraction and non-baseline missing count, tagged acquisition-sensitive). `M5ClinicalPreprocessor` supports fold-local training quantile winsorization (optional, disallowed under m4_compatible), training-only median imputation, categorical encoding, support/constant/duplicate/linear-dependence filtering and scaling; `GuardedM5Preprocessor` enforces fold isolation. Restricted clinical-value spaces reject acquisition-sensitive raw features and produce zero acquisition-sensitive encoded columns; tests enforce no silent re-entry.
- `modeling/m5_runner.py`: resumable checkpointed staged campaign (`novartis-pfs m5-campaign` / `scripts/run_m5_campaign.py`) reusing verified M4 B01/B02 checkpoints after checksum/fingerprint verification and deterministic outer refit reproduction. Runs Stage A missingness-policy comparisons, Stage B 12 independent block ablations, Stage C bounded clinically justified combinations, Stage D limited regularized XGBoost native Cox cross-check, paired patient-level bootstrap against B01/B02, predeclared S01/S02/S04/S05 robustness for references and Stage C/D candidates, separate S03 input-ablation and retrained-without-acquisition diagnostics, and S06 development-only subgroup diagnostics. Local checkpoints/OOF remain under ignored `artifacts/m5/`; committed evidence is aggregate only.

## K01 calibration deployment layer (implemented)

- `features/m5_factory.py` extended with shared `M5SharedFeatureSources` base and `M5InferenceSources` (no survival targets) plus `load_m5_inference_sources` / `build_m5_inference_features` reusing exact `_build_m5_feature_frame` feature construction. Training `M5FeatureSources` retains targets separately; inference never constructs/fabricates targets.
- `deployment/k01_pipeline.py`: locked B_ECOG production fit on frozen 974-patient development partition (fresh training-only preprocessing + Ridge Cox penalizer=0.1 l1_ratio=0.0), dynamic inference loading/prediction, strict submission frame/file validation (exact columns/IDs/finite non-Boolean/non-complex/UTF-8), dynamic sample-submission alignment, aggregate summaries.
- `deployment/k01_verification.py`: separate fixed-config 15-fold CV verification and B_ECOG robustness with reused M5 checkpoints + frozen additional ECOG-availability scenarios, S03/S06, guardrails.
- `deployment/k01_source_export.py`: readable AST-based source exporter. Starting from explicit section roots for the locked K01 path, it resolves internal local imports/aliases, computes the transitive definition closure, deduplicates identical source definitions (for example `ID_PATTERN` shared by `modeling/types.py` and `validation/splits.py`), orders definitions by dependency, classifies stdlib/third-party imports and rejects unreviewed imports, local-project runtime imports and naming collisions with differing source. It exports the exact readable source text only; no compressed or encoded payloads are created.
- `deployment/k01_notebook.py`: deterministic human-readable notebook generator (K01.2 architecture, permanent) producing ordinary executable plain-Python cells organized into nine documented sections (configuration/imports, data loading/validation, feature engineering, frozen development partition reconstruction, fold-verified preprocessing, Ridge Cox training, test inference, submission generation/validation, aggregate execution summary). Required third-party libraries are imported directly in Section 1 without versions; there is no separate runtime dependency diagnostics section. Predictive definitions are exported verbatim from the authoritative repository in dependency order with inspectable provenance (source file, symbol, source definition/file SHA-256, notebook cell mapping, locked config and starting commit); provenance v2 records per-definition verification and source-payload policy scans. The generator and generated notebook contain no Base64/compressed/encoded source payloads, no embedded ZIP/modules, no runtime module reconstruction, no `exec()` dynamic source execution, no obfuscated code and no runtime local-project imports. Legacy K01.1 execution contract remains preserved: internet access prohibited; competition data root defaults exactly to `/kaggle/input/competitions/novartis-breastcancer` (directory structure identical to local `data/`) while allowing configurable local paths (`K01_DATA_ROOT`, optional `K01_INFERENCE_ROOT`, `K01_INFERENCE_SPLIT`, `K01_SUBMISSION_PATH`); dependencies configured in Kaggle's "Install dependencies" section (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`; no lifelines); no runtime pip installation commands and no custom wheelhouse/offline-bundle management, with no separate runtime dependency diagnostics section, no dependency version checks/comparisons/warnings, and required third-party libraries imported directly. The executor runs notebook code cells locally for parity and synthetic tests.
- `deployment/k01_parity.py`: three-way inference parity (authoritative local pipeline vs archived accepted K01.1 notebook at commit `d1ccfa8f7909054848943346e1c97e21b9986816` vs new K01.2 readable notebook) covering training membership fingerprint, raw/encoded feature names/order/values, missingness masks, fitted parameters, predictions/ranks, submission ID alignment and verified provenance-to-source/cell mapping; synthetic dynamic inference fixtures (arbitrary sizes, mixed STUDYTYPE, missing/empty tables, unseen categories, duplicate visit keys, row-order invariance, invalid IDs, target columns ignored) are compared across all three implementations.
- CLI `novartis-pfs k01-infer`; scripts `run_k01_verification.py`, `generate_k01_notebook.py`, `verify_k01_parity.py`. Evidence: `reports/K01_calibration_readiness.md`, `K01_offline_dependency_report.md`, `K01_2_readable_notebook.md`, `k01_fixed_config_cv.json`, `k01_robustness_results.json`, `k01_notebook_provenance.json` (v2), `k01_local_notebook_parity.json` (three-way v2); notebook `notebooks/k01_ecog_calibration.ipynb` (42 cells: 11 Markdown, 31 plain-Python code cells in 9 sections).

No M5 result is represented as clinical trial performance or the official combined Kaggle score. Patient-level OOF predictions, checkpoints and fitted preprocessing artifacts remain local/ignored. The validation layer trains no model in M3 and remains compatible with configurable CPU/GPU model backends in later authorized milestones.

## M6 advanced survival modeling (implemented)

- `modeling/m6_models.py`: exact oracle-comparable pair construction; regularized linear and spline-additive pairwise survival ranking with mean softplus(r_j-r_i); compact tanh MLP pairwise ranking with analytic gradients; right-censored lognormal AFT; regularized piecewise-exponential survival model with fixed post-landmark intervals, optional late-interval ECOG effects and exact integration to restricted mean survival time (risk = negative RMST); spline-expanded Ridge Cox; shallow XGBoost native `survival:aft` wrapper with label-bound verification and risk = negative predicted survival time. All models are deterministic, fit only on training matrices, and preserve higher = greater progression risk.
- `modeling/m6_runner.py`: checkpointed/resumable staged M6 campaign on frozen M3 folds; reuses verified M5 checkpoints for B01/B02/C_SHARED_TRANSFER_V2; nested inner selection for candidate grids; strict complete 15-fold validation; paired fold deltas and paired patient-level bootstrap against K01/B01/B02/C_SHARED_TRANSFER_V2; robustness (M3 + K01 ECOG availability scenarios) for shortlist; S06 subgroup diagnostics for all complete candidates; within-fold OOF rank complementarity; aggregate reports only. C3 survival forest is predeclared but blocked by absent `sksurv`/`scikit-learn`, documented without environment destabilization. No notebook/submission.

## K02 XGBoost AFT calibration deployment (implemented)

- `deployment/k02_pipeline.py`: locked M6 `C1_AFT_XGB_ECOG` fixed-configuration (`aft_d2_eta0.05_n100`) production/inference pipeline reusing authoritative M5 feature construction (`clinical_baseline + ecog`, `clinical_value_focused`) and M6 `fit_xgboost_aft_model`; frozen 974-patient development-only fit with confirmation isolation; AFT target bounds verification (`tau=PROGRESSDAY-99`, observed lower=upper=tau, right-censored lower=tau/upper=+inf); risk = `-predicted_survival_time` with finite negative predictions explicitly allowed; strict dynamic submission validator (`USUBJID,prediction`, UTF-8, finite numeric non-Boolean/non-complex, no positivity requirement) and `novartis-pfs k02-infer` local CLI.
- `deployment/k02_verification.py`: fixed-configuration 15-fold CV with paired fold/bootstrap comparisons vs recomputed fixed K01 and M6 nested C1; exact fixed K01 robustness recomputation with all 13 frozen M6 scenarios for both models; target bounds, failure, finite-prediction and guardrail evidence; patient-level OOF only under ignored `artifacts/k02/`.
- `deployment/k02_source_export.py` + `deployment/k02_notebook.py` + `deployment/k02_parity.py`: deterministic plain-Python human-readable notebook `notebooks/k02_xgb_aft_ecog.ipynb` generated by exporting only K02 pipeline/model/feature/preprocessing source closure verbatim with provenance v2; mandatory Kaggle environment/default root/dynamic cohort/offline dependency contract (`numpy==2.5.5`, `pandas==2.3.3`, `scipy==1.18.1`, `xgboost-cpu==3.5.0`; no runtime pip/wheelhouse/lifelines/scikit-survival; CPU); local-vs-notebook parity including target bounds, parameters, rounds, model structure, predictions/ranks and synthetic dynamic cohorts.

## Design direction (provisional until evidence)
A domain-generalized landmark survival ensemble is a research direction, not a validated solution. Prioritize a compact shared clinical model, then evaluate an extended registry branch and harmonized transforms. The 1,146 labeled registry patients support regularized statistical models and low-complexity nonlinear learners; richer longitudinal architectures need evidence before adoption. Explicitly recognize unlabeled clinical trial shift. A single shared model may outperform routing and must remain a comparator.

Pipeline: configurable dataset loader -> structural and temporal validator -> patient feature factory -> fold-local preprocessing and feature selection -> survival model -> OOF evaluation -> optional ensemble -> local test prediction and submission contract validation. STUDYTYPE routes predictions and computes metrics; never learn from identifiers or synthetic test distribution. When authorized, generate Kaggle deployment from this exact pipeline.

## Proposed repository layout
```
AGENTS.md
README.md
pyproject.toml                 # create/pin after actual compatibility verification
.gitignore
data/                          # pre-existing 19 competition CSV files, immutable
docs/                          # architecture, competition, validation, roadmap, etc.
src/novartis_pfs/
    data/
    features/
    survival/
    models/
    validation/
    domain/
    ensemble/
    interpretation/
    submission/
configs/
scripts/
tests/
experiments/
reports/
artifacts/                     # local generated outputs default
submissions/                   # local outputs; commit only explicitly authorized artifacts
deployment/kaggle/             # dormant until submission campaign
```
Only create meaningful packages in M1; use minimal scaffolding. Favor small composable modules, typed configuration, clear CLI, immutable raw data, explicit train/validation/test boundaries, predictable error messages and testable functions. Avoid empty framework layers.

## Research branches
1. Compact baseline: clinically interpretable train-supported baseline variables, landmark Cox ridge/elastic-net; compare constant risk sanity.
2. Feature groups: ECOG, QoL, prior systemic therapies, vitals, ECG, safety/medical counts, prior radiation/surgery; each evaluated separately and with controlled interactions. Use baseline/latest/change, observed-window trends only where sufficient measurements and semantic support.
3. Nonlinear censored objectives: regularized CatBoost/XGBoost Cox, AFT, survival forests, survival gradient boosting or ranking approaches; select after data/validation audit, test signs and censoring semantics.
4. Domain robustness: separate shared and registry feature sets; test structural masking, removal of collection-pattern signals, subgroup shifts, stable predictors. No trial labels locally. No alias reconstruction.
5. Ensembling: complementary models with fold-safe risk-scale harmonization and OOF-only fitting of weights inside training portion; compare simple equal weighting. Domain-specific choices require robust evidence; trial cannot be directly tuned locally.
6. Interpretation: stable associations across folds, permutation/ablation and coefficient direction where appropriate; no causal or clinical utility claims.

## Deployment
Notebook generation only after Architect recommendation and Owner authorization. Pin source commit/config; export authoritative local Python definitions verbatim into human-readable ordinary notebook cells (permanent K01.2 architecture; no encoded/compressed payloads, runtime module reconstruction or local-project runtime imports); use the definitive K01.1 environment contract and path adapter; compare local vs archived prior notebook vs new notebook on identical fixtures/inputs (features, missingness, preprocessing, parameters, predictions, ranks, submission ID alignment); test clean offline execution, dynamic hidden cohort handling, memory/runtime and submission validator. Owner submits manually.

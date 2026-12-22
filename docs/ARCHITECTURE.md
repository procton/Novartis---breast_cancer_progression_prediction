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
- `modeling/models.py`: constant-risk, lifelines Cox ridge/elastic-net (Efron partial likelihood, Breslow baseline, convergence checks), and XGBoost CPU native `survival:cox` (signed labels negative=censored, fixed boosting budget, hazard-ratio-scale predictions); backends configurable for future GPU-capable work.
- `modeling/contracts.py`, `bootstrap.py`, `perturbations.py`, `m4_runner.py`: frozen M3 manifest validation, paired patient-level bootstrap, deterministic S01/S02/S04/S05 perturbations, development-only S06 subgroup support, checkpointed resumable nested campaign and aggregate report generation (`novartis-pfs m4-campaign` / `scripts/run_m4_campaign.py`). Patient-level OOF predictions, checkpoints and fitted artifacts remain under ignored `artifacts/m4/`.

No model, OOF predictions, confirmation performance or empirical thresholds are produced by the validation layer; it is designed for CPU-first local use and configurable CPU/GPU model backends in later authorized milestones.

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
Notebook generation only after Architect recommendation and Owner authorization. Pin source commit/config; package local code, compatible offline dependencies/authorized assets and path adapter; compare local vs notebook fixture features/predictions, test clean offline execution, check dynamic hidden cohort handling, memory/runtime and submission validator. Owner submits manually.

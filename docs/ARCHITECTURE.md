# Architecture — local-first landmark survival ranking

## Local-First, GPU-Enabled Development (mandatory)

Local CPU and memory constraints apply to local execution only. They must not prevent investigation of promising advanced architectures that can run on Kaggle GPUs.

Maintain configurable CPU/GPU backends where applicable. Use reduced-cost local configurations for preliminary verification and full-capacity configurations for authorized Kaggle execution.

The local repository remains the single source of truth. Do not generate any Kaggle notebook during M2.

Local M2 data intelligence gates advanced feature/model work: preliminary candidate spaces (`F_SHARED`, `F_REGISTRY`, `F_HARMONIZED`) and structural domain incompatibilities are recorded in `reports/m2_feature_space_manifest.json`; advanced architectures, including GPU-capable candidates, may be investigated later within configurable backends but require authorized Kaggle execution for full-capacity runs and notebook generation only on explicit approval.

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

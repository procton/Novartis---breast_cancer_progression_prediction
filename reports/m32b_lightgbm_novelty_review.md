# M32B LightGBM historical novelty review (source-level review only; no training)

## Scope
Bounded historical source-level review requested by the M32B authorization. Owner confirmed LightGBM 4.6.0 is natively available in the observed Kaggle CPU runtime. **No LightGBM model was trained or installed in M32B.** This review inspects the existing repository and current documented LightGBM objective/categorical APIs only.

## Repository search findings
The repository contains no LightGBM implementation, configuration, candidate, experiment result or model code in `src/novartis_pfs/`, `configs/`, historical research reports or tests. Before M32B, LightGBM appeared only in M32A metadata as a transitive dependency of the blocked TabPFN package (`reports/m32a_*`), not as a project model.

## Questions and determinations
| Question | Determination |
|---|---|
| Previously evaluated in project? | **No.** No project source/config/report used LightGBM as a model. |
| Survival-specific objective implemented? | **No.** LightGBM has no native Cox/survival likelihood objective in its documented standard objectives (regression, binary, multiclass, cross-entropy, lambdarank/ranking variants). |
| Custom Cox gradients evaluated? | **No.** No project LightGBM custom Cox gradient/Hessian implementation exists. |
| Comparable-pair objective evaluated? | **No.** Project pairwise survival objectives used NumPy/SciPy/XGBoost/CatBoost/Ridge paths, not LightGBM. |
| Discrete hazard classification evaluated? | **No.** Historical discrete-time interval models used other implementations, not LightGBM. |
| Native categorical handling evaluated? | **No.** M32B tests native categorical handling for CatBoost Cox on F2; LightGBM native categorical was never evaluated. |
| Any prior rejection caused by dependency availability? | **No project rejection.** LightGBM was never proposed as a candidate and therefore never rejected on dependency grounds; the M32A observation was only a TabPFN transitive dependency. Owner now confirms native availability (4.6.0). |

## Current API capability review
- LightGBM 4.6.0 supports standard regression/binary/multiclass/ranking objectives, custom objective callables requiring gradient and Hessian, and native categorical feature handling (`categorical_feature` / pandas category semantics with optimal category partitioning). It does not provide a stock survival Cox/AFT objective; a Cox partial likelihood implementation would require custom gradient/Hessian with risk-set normalization and careful tie handling.
- Native availability removes the dependency-access barrier if Architect/Owner authorize a separate experiment, but availability alone does not establish survival objective correctness, numerical parity or competitive gain.

## Recommendation
A **future, separately authorized** bounded experiment is materially plausible and worth predeclaring only as a matched diagnostic: LightGBM custom Breslow Cox gradient/Hessian (or an explicitly censoring-aware discrete-hazard classifier) with native categorical handling versus matched XGBoost Cox, CatBoost Cox, and a no-categorical control on the same frozen 974-patient/15-fold partition. **Do not run it in M32B.** Recommendation is conditional on M32B results and Architect/Owner review; LightGBM was not trained here and no LightGBM candidate is in the M32B panel.

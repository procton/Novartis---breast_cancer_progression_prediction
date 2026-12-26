# M16.1 — Independent Empirical Bayes Survival Screening

## Status

**NO_FURTHER_SURVIVAL_VALIDATION**

- Stop condition: `M16_1_NEGATIVE_SURVIVAL_SCREENING`
- Starting checkpoint: `ba7423e9ba8f3afbbeda2bc040775c139d54dd67`
- Config: `configs/m16_1_independent_eb_survival.json` SHA-256 `cc2e35f688b7d2b20031f8f7db6ce105d549d6d1e75c1c8d3443d7b098ac2fa7`
- Scope: CPU-only, frozen 974-patient development partition only; confirmation partition not accessed; no hidden-test access, external acquisition, GPU, new dependencies, notebook generation/execution, submission, full-data refit, parameter search or automatic promotion.
- M16 negative joint-model gate preserved; joint empirical Bayes branch remains closed. K03/K04.1a remain immutable reference deployment solutions.

## Stage A — Independent representation qualification

- Qualification rule was explicitly applied **after** reviewing M16 measurement reconstruction evidence and **before** evaluating any survival outcomes; M16 negative gate is unchanged and joint branch remains closed.
- Independent EB qualified: **True** (M16 committed evidence/checkpoint hashes and internal checks verified; recalculation consistent).
- Pooled patient-balanced standardized RMSE: independent EB 0.685344 vs best fixed simple comparator 0.746138 (`last_available_earlier_measurement`): relative improvement **8.1479%** (threshold >= 2%).
- Improved folds: **5/5** (threshold >= 3); all six channels improved: **True**.
- ECOG standardized RMSE relative improvement 2.5705% (degradation -2.5705%; limit <= 2%); ECOG ordinal RMSE degradation 4.0502% (limit <= 5%).
- Secondary contradictory evidence explicitly acknowledged: patient-balanced standardized MAE relative change 9.6430% (degradation; not a predeclared qualification threshold).
- Numerical convergence, covariance positive definiteness, support, finiteness and posterior isolation checks PASS; no survival outcomes used in qualification.

## Stage B — Locked three-candidate survival screening (repeat-2027, five outer folds)

Locked panel: `REF_K03`, `M16_1_LEGACY_QOL_CONTROL` (K03 A/B + accepted M5 QoL summaries), `M16_1_INDEPENDENT_EB` (K03 A/B + locked two-feature independent EB basis); K03 baseline clinical/ECOG features preserved; component C unchanged; accepted AFT/Cox families/params/objectives/seeds/budget/training-reference ECDF normalization and equal 1/3 weights preserved.

| Candidate | Clean primary C-index | Δ vs K03 | Nonneg folds vs K03 | Δ vs matched control | Worst robustness Δ vs K03 | Worst frozen Δ vs K03 | Worst schedule Δ vs K03 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `REF_K03` | 0.656512 | +0.000000 | 5/5 | N/A | +0.000000 | +0.000000 | +0.000000 |
| `M16_1_LEGACY_QOL_CONTROL` | 0.641350 | -0.015162 | 0/5 | -0.015162 | -0.016061 | -0.016061 | -0.015787 |
| `M16_1_INDEPENDENT_EB` | 0.654868 | -0.001644 | 3/5 | +0.013518 | -0.002923 | -0.002923 | -0.002485 |

- Stage B route assessment: independent candidate passed screening: **False**; Stage C activated: **False**.
- Reference K03 repeat-2027 clean primary: 0.656512461 (exact accepted reference).

## Stage C — Conditional repeated validation (15 frozen folds)

- **NOT ACTIVATED**: independent candidate failed both Stage B screening routes; no 15-fold survival validation was launched (branch closed per predeclared rule).

## Resources, evidence and limitations

- CPU-only; peak RSS 333620 KiB (0.318 GiB; target <2 GiB, hard ceiling 10 GiB); campaign wall 72.91 s (budget 1800 s); first-fold runtime 5.49 s; Stage B fresh folds 26.79 s; Stage C activated: False.
- Runtime: Python 3.13.7, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.5.0; no new dependencies; Kaggle Install dependencies empty.
- Stage B paired bootstrap B=2000 seed=3201 fixed OOF common patient weights; frequencies are not posterior probabilities. Repeated development CV is exploratory and not independent confirmation; accumulated development-set selection uncertainty is disclosed. No trial performance, clinical effectiveness or official combined-score claim is made.
- Latent feature stability under missing-modality/schedule perturbations is reported aggregate-only in `m16_1_robustness_results.json`; patient-level predictions/checkpoints remain only in ignored `artifacts/m16_1/`.
- Protected historical M16 evidence (including its negative gate), K03/K04.1a, raw CSVs, frozen M3 partitions and notebooks were verified unchanged before execution; confirmation partition untouched.

## Recommended next action

Stop at `M16_1_NEGATIVE_SURVIVAL_SCREENING` and await Architect review and Owner authorization; do not automatically promote a candidate, expand the panel, reopen the joint model, access confirmation, refit on all competition patients, generate a notebook or submit.

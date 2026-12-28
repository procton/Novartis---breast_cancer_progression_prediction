# M23.1 Metric-Aware Domain Specialization Feasibility

Status: **PASS_WITH_ROUTING_COMPLIANCE_UNCERTAINTY** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `c1115d3582020f7c74f61cb33ac10569e98217ccadae2ffaaaf927dd492f0e91` · Fingerprint `484bb7b07e39eaea925fd92917dc2e43b8878b82d50cdd758e6d9191d3e364d6`

## Metric mathematics verified
- Official score = **0.5 × C_registry + 0.5 × C_trial**, each computed separately with `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`.
- **No cross-study patient comparisons** are required; pooled C differs from the official equal within-study average (synthetic verification PASS).
- **Strictly increasing study-specific monotone transformations** leave both within-study C-indices unchanged (exp/affine/cube/rank-power checks PASS).
- **No common cross-study risk-score calibration or absolute probability scale** is required by the metric.
- Metric edge conventions verified against lifelines, independent pairwise oracle and project evaluator: event-event tied times excluded, event-censor equal time included, risk ties half weight, higher prediction earlier risk.

## STUDYTYPE roles
| Role | Status |
|---|---|
| Direct predictive feature | **PROHIBITED** — constant in labeled training (all registry); no trial labels; identity/routing metadata; governance forbids. |
| Evaluation grouping variable | **DOCUMENTED** — official scoring computes within-study C separately and averages. |
| Deterministic routing variable | **MATHEMATICALLY COMPATIBLE BUT NOT AUTHORIZED IN M23.1** — official project documentation in repository does not explicitly settle routing permission; project governance requires separate Architect/Owner approval. STUDYTYPE is present in test schema but no routing code is implemented here. |

## Prospective architectures
| ID | Hypothesis | Availability assumptions | Benefit | Failure modes | Already tested? |
|---|---|---|---|---|---|
| A | Shared clinical model for both studies | shared baseline/ECOG/clinical core; partial missing longitudinal | no routing approval; transferable | registry documentation shift; trial unknown | Yes (K03/K04.1a) |
| B | Registry specialist with unchanged trial fallback (QRS/PR H5) | routing approved; registry ECG QRS/PR present; trial fallback fixed | directly uses registry-only clinical signal; 0.5 contribution | routing compliance; overfit; fallback parity | No dedicated QRS/PR specialist |
| C | Trial-oriented reduced clinical representation | only shared low-missing features; train registry only | potentially robust to structural absence | lower registry performance; unfalsifiable locally; M14B/M8C negative | Partially (M14B/M18) |
| D | Robust fallback when modalities absent | stress missingness patterns proxied from registry | protects against trial absence | stress not trial distribution; no direct validation | Yes (M5-M23 robustness, M23 V4_N08) |

## Compliance uncertainty
Mathematical compatibility of independent within-study prediction does **not** create permission for deployment routing. The available official documentation in this repository lacks an explicit clause granting study-specific routing; project governance treats STUDYTYPE as routing/diagnostic metadata and prohibits direct predictive use. No production routing, no trial-supervised fitting, no notebook changes are authorized in M23.1. Any routing hypothesis must be reviewed and authorized separately before implementation.

## Deliverables
- `reports/m23_1_metric_domain_analysis.json`
- `reports/m23_1_domain_specialization_feasibility.md`

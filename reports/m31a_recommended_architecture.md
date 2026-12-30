# M31A — Ranked Recommendation and Rationale

**Recommended architecture for potential M31B:** **Architecture B — Study-Specialized Registry/Trial Inductive Solution** (conditional on explicit Architect review and Owner authorization for documented STUDYTPE routing; if routing is not authorized, fallback recommended architecture is Architecture C).

**M31A final status token:** `M31A_CONDITIONAL_OPPORTUNITY_REQUIRES_GOVERNANCE_REVIEW`.

## 1. Predeclared rubric and baseline scores

| Architecture | Legit. evidence (0.25) | Portability (0.20) | Complementarity (0.15) | Competition alignment (0.10) | Reproducibility (0.10) | CPU/deps (0.10) | Compliance (0.10) | Weighted 0-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 3 | 3 | 5 | 4 | 2 | 2 | 2 | 62.00 |
| B | 4 | 4 | 5 | 5 | 4 | 4 | 2 | 81.00 |
| C | 3 | 4 | 5 | 3 | 4 | 4 | 5 | 78.00 |

**Baseline ramp:** B > C > A.

## 2. Sensitivity analysis (rubric was not designed to force a preferred winner)

| Scenario | Rank order | Score A | Score B | Score C |
|---|---|---:|---:|---:|
| `compliance_risk_weight_x2` | C > B > A | 60.00 | 77.27 | 80.00 |
| `evidence_and_portability_plus_10pp` | B > C > A | 60.00 | 80.00 | 76.19 |
| `feasibility_weight_x2` | B > C > A | 58.18 | 80.00 | 79.09 |

- Under baseline weights B ranks first at 81.0 vs C 78.0 vs A 62.0. Doubling the compliance/governance-risk weight moves C to first because B's study-routing requirement is currently prohibited and unvalidated on trial outcomes. Doubling feasibility also keeps B close; evidence+portability emphasis favors B. The recommendation is explicitly conditional, not a claim that B is compliant today.

## 3. Why Architecture B is recommended

- **Largest verified architectural difference from K06:** public LB0.74 explicitly uses study-specific feature tables, component mixes, weights and adjustments; current K06 is unified. Official metric separately evaluates studies with equal 0.50 weight. Synthetic math confirms separate inductive branches can improve average within-study ranking when study directions differ.
- **Interpretable matched-control test:** B can be tested against REF_K06 plus unified controls `U_R` and `U_T`; the incremental effect of routing is isolated from feature/model content, and registry branch still has locked Route A thresholds.
- **Feasible with existing CPU stack:** no external models, no runtime installs, no leaderboard weights; both branches fit on registry labels only, so no trial-label presupposition or unauthorized data access.
- **Honest limitation:** trial branch cannot be empirically validated locally. It must be predeclared from portable-feature and transportability assumptions and evaluated only on registry stress proxies; no trial C-index or official combined score claim. Passing stress proxies does not prove trial performance.

## 4. Why not A or C as first recommendation

- **A (Faithful Safe Reconstruction, 62.0):** highest complexity and dependence on blocked CatBoost/TabPFN/SurvivalPFN; removing leaderboard weights/transductive ranks/masked features destroys fidelity to LB0.74, and most components have weak/negative isolated historical evidence. Valuable element source, not best first M31B bet.
- **C (Independent Challenger, 78.0):** lowest compliance risk and genuine independence from K05/K06; however it cannot exploit the separate-study metric as directly, treatment-aware feature inclusion still needs review, and historical component evidence is modest; best fallback if study routing is denied.

## 5. Implementation-ready recommendation

- Execute **M31B Protocol** in `reports/m31b_proposed_protocol.json` only after explicit governance decisions on (1) documented STUDYTPE routing and (2) optional treatment-aware view. If routing denied, switch M31B to Architecture C with same validation/reporting machinery.
- **Stop now after M31A.** No M31B implementation, real-patient training, K07, notebook, Kaggle execution, submission or leaderboard probing is authorized until Architect review and Owner authorization.

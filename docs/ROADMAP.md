# Roadmap (milestone-gated)

M0 closed: documentation supplied, private repository access verified, 19 CSV paths inventoried; owner confirmed CPU-first host and private repo use. File contents have not yet been comprehensively audited. M1 is next; each subsequent milestone requires architect review/owner authorization.

| ID | Purpose | Exit evidence |
|---|---|---|
| M1 | Bootstrap local repo/environment | Governance installed, actual environment/deps inventoried, raw files unchanged, basic loader/inventory checks, smoke tests, clean checkpoint pushed |
| M2 | Data intelligence | Exact counts/schema/time/keys/coverage, event/censoring and missingness audit, feature support/shift risks, aggregate report and data semantics |
| M3 | Metric and validation | lifelines equivalence, tie/sign tests, frozen patient folds, leakage tests, predeclared robustness and confirmation suite |
| M4 | Survival baselines | constant sanity, compact ridge/elastic-net Cox and at least one regularized nonlinear comparator if feasible; OOF evidence and resource profile |
| M5 | Feature research | atomic group ablations of clinical, history and longitudinal features; fold-local manifests |
| M6 | Advanced survival models | alternative censored objectives/models, controlled tuning and champion comparisons |
| M7 | Domain generalization | shared vs registry/harmonized models, structural masking, subgroup stress tests with explicit limitations |
| M8 | Optional external/pretrained methods | owner-approved eligibility/licensing/provenance, leakage and benefit checks; skip if no credible advantage |
| M9 | Ensemble research | fold-safe complementary ensembles, weights/normalization and robustness comparisons |
| M10 | Interpretation/robustness | stable associations, subgroup/missingness sensitivity, failure cases; no causal claims |
| M11 | Final local audit | locked configuration, reproducible training/inference and validated release candidates |

Kaggle campaigns K01, K02, ... K-FINAL occur only when candidate evidence justifies a leaderboard test and the owner authorizes. No fixed mandatory notebook milestone. Each campaign records commit, config, feature manifest, split ID, local metrics, robustness, notebook equivalence/runtime, submitted date and public score; private score after conclusion. Owner selects up to two final submissions under the rules. Target final review sufficiently before March 18, 2027, reserve time for scoring and remediation.

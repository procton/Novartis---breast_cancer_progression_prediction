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

M8 note (2026-12-23): M8A foundation-model research completed and architecturally accepted at `d4d9b300bf73448ab7defeb9762c6d48b1520081`. M8B.1 revised GPU-first research infrastructure (research vs submission notebooks, Mitra-v2/TabICLv2/native survival/CPU complements, frozen validation protocol, result import and provenance tooling) is complete locally and awaiting Architect review plus Owner manual GPU execution; blocked models remain pending approval; K03 remains reference deployment champion; no Kaggle execution/submission or M9 advance.

M8B.1a note (2026-12-23): corrected scientific integrity/efficiency issues from Architect review of c17f86d while preserving M8B.1 architecture: partition-local outer/inner-training and add-one inner-validation pseudo targets with adversarial isolation tests; fit-once/predict-many lifecycles (explicit TabICLv2 lifecycle; documented Mitra single-official-call multi-query strategy for upstream API limitation); Stage D deterministic-refit single-fitted-state clean+stress evaluation with tolerance verification; honest Mitra subprocess/device-polling vs in-process CUDA telemetry and measured-anchored campaign resource estimates; exact default Kaggle root `/kaggle/input/competitions/novartis-breastcancer`; Stage B preflight gate and Stage C/D explicit authorization gates. No Kaggle execution/submission; K03 unchanged reference champion; awaiting Architect review.

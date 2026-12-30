# M32A SurvivalPFN assessment

**Model-specific status:** `M32A_MODEL_ALREADY_EVALUATED_NEGATIVE` — **no new experiment recommended**.
**Rubric snapshot:** baseline score **59/100** (below 60 conditional threshold).

## Exact identity and artifact identity
- Model family: SurvivalPFN v0.1 synthetic-survival-prior event-time distribution transformer.
- PyPI `survivalpfn` latest **0.1.0** uploaded 2026-12-03; Python>=3.11; requires torch<3,>=2.15, huggingface-hub, lifelines, numpy, omegaconf, scikit-learn, scipy, tqdm.
- HF `shi-ang/SurvivalPFN` Apache-2.0, revision `a4ccf9950c73723ca20296f624e649f344e2165a`; only checkpoint `survivalpfn_v0.1.pt` **75,435,990 bytes**, SHA-256 `a7b844809ad2dc5a675384704f7b6d85dfb88e96b82031c4542ce90a4fd439bb`.
- Local ignored asset `experiments/local/m8a/checkpoints/survivalpfn_v0.1.pt` matches size and SHA-256; never downloaded or updated in M32A. No newer checkpoint observed on HF.
- License: Apache-2.0 code and checkpoint; synthetic right-censored survival-prior pretraining documented; no competition/patient data described. License is clear and competition-compatible in principle, subject to external-model authorization and exact pinning.

## Public usage versus historical project evaluation
- Public notebooks place SurvivalPFN inside the **trial-only Day100** component with weight 0.35 of Day100 (which is 0.21 trial share in the seven-ranker blend), using `landmark_table` features and a 50/50 rank combination of negative median and negative RMST; LB0.74 active path fails loudly if missing.
- Historical M8A evaluated the **same checkpoint and upstream implementation** CPU-only on the frozen development folds:
  - `SURVIVALPFN_V01_COMPACT` clean primary **0.607937** (delta vs K03 **-0.041991**, CI [-0.058509,-0.025541]), 0/15 fold wins; all seven distribution-to-risk conversions 0.6076–0.6091.
  - `SURVIVALPFN_V01_TRANSFER_SVD99` **0.590102**; complementarity mean within-fold Spearman ~0.772; negative stress robustness.
- The public role differs materially in feature table (`landmark_table`), trial-only ensemble position and risk conversion. However, this is the same asset/model family with uniformly negative standalone evidence; public uses governance-sensitive landmark/visit/missingness features and public-board-derived outer weights. There is no new checkpoint, release or affirmative evidence.

## Technical feasibility if ever reconsidered
- Existing isolated CPU environment has torch 2.16.0+cpu, survivalpfn 0.1.0 local clone and verified checkpoint; M8A CPU inference ~0.37 s/fold and peak ~542 MiB. Not present in main `.venv` or validated native profiles.
- No runtime diagnostic or installation was performed; no real-patient inference in M32A.

## Decision
Do not spend a conditional M32B hypothesis on SurvivalPFN. Its Apache-2.0 license removes the legal blocker that blocks TabPFN, but the scientific evidence is negative and the public-role difference is insufficiently promising relative to CatBoost (which also has a native survival objective and weak positive historical ensemble signal) and the safe kernel correction. Reopening would require genuinely new predeclared evidence/role and explicit external-model authorization.

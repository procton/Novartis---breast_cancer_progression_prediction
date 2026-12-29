# 16 — Ranked research opportunities (Phase IX)

Ranking criteria (equal-weight ordinal 1–5, 5 best; no numerical leaderboard gains are claimed):
**E** evidential support from this audit; **P** statistical power of the proposed test at n = 974;
**V** value if true (registry and transport); **C** cost/CPU/Kaggle-native feasibility;
**R** risk of leakage/overfit/governance conflict (5 = lowest risk).

| rank | direction | E | P | V | C | R | total | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **D1 Block Information Resolution Study (BIRS)**: likelihood-ratio screen of information blocks vs cross-fitted K05 baseline | 4 | 5 | 3 | 5 | 5 | 22 | **recommended** |
| 2 | D2 Interaction-structure identification: where does the depth-2-tree gain over linear (+0.011…+0.014) come from, then a structured low-order interaction model | 3 | 3 | 3 | 4 | 4 | 17 | candidate (follows D1) |
| 3 | D3 Joint longitudinal trajectory (existing M25R/M27 idea) | 2 | 2 | 3 | 1 | 3 | 11 | defer; conditional on D1 |
| 4 | D4 Corrected M26: censoring-weighted Borda scalarisation | 3 | 1 | 2 | 3 | 4 | 13 | low; headroom ≤ 0.004 |
| 5 | D5 Suspend objective-engineering branch | 5 | — | — | 5 | 5 | n/a | adopt as a decision, not an experiment |

## D1 — Block Information Resolution Study (recommended; original)

* **Hypothesis.** For at least one of ≤ 8 pre-declared documented information blocks Z_b, the
  conditional log-hazard has a non-zero coefficient given the cross-fitted K05 score: γ_b ≠ 0.
  Null: γ_b = 0 for all b.
* **Mechanism.** The nested Cox model h(t|·) = h₀(t)exp(β·s̄ + γ'z) with free slope β on the baseline
  score s̄ is the most powerful test of added information; ΔC is a lossy summary of it
  (`11` §2: power 0.54 vs 0.11 at ΔC = +0.0026; 0.975 vs 0.34 at +0.0068).
* **Mathematics.** LRT = 2(ℓ(β̂,γ̂) − ℓ(β̂₀,0)) ~ χ²_df asymptotically; permutation within s̄-deciles
  as the exact-conditional check; spike-in positive control to measure achieved power on the real design; FDR (BH) across blocks.
* **Information.** Existing documented fields only (prior-therapy interval panel P; ΔQTcF/ECG
  exposure; ECOG state block; site-count nonlinearity; PriorRAD/SUR recency; SAE/CTC detail slots as
  opaque sets; vitals change; QoL change; negative-control monitoring proxies).
* **Support.** n = 974, 515 events → SE(γ) ≈ 0.044 per standardised column; MDE ≈ HR 1.13/SD
  (population ΔC ≈ +0.004–0.005); 1-df blocks only for primary tests.
* **Versus previous experiments.** Prior tests (ΔC gates; locked trees) had MDE above the
  hypothesised effect; this one does not. It re-asks the same questions the project asked with a
  valid and powered statistic and additionally gives a *calibrated* answer on "absence".
* **Novelty.** Not a new model: a new *decision procedure* for the research program.
* **Competitive value.** Indirect: it identifies, or rules out, the blocks worth integrating;
  prevents spending on empty directions; yields a list a later modelling campaign can use.
* **Confounders.** Cross-fitting dependence between s̄_i and other patients' outcomes (checked by permutation and by
  per-repeat analysis); block correlation with baseline covariates (handled by conditioning on s̄ and, secondarily, on the
  full baseline matrix); missingness patterns (explicit indicators, MAR not assumed).
* **Failure modes.** Misleading positive from missingness-pattern leakage of outcome-related acquisition
  (negative-control proxies guard); misleading negative from baseline score absorbing the information
  (reported as "no added information beyond K05", which is the meaningful statement); non-proportionality
  (tested with Schoenfeld-type check).
* **Leakage safeguards.** Day ≤ 99 eligibility with P2-style guard; the K05 scores are the existing out-of-fold arrays (patient i never in its own training set); no
  confirmation data; no hidden-test statistic.
* **Matched controls.** Same-dimension permuted blocks (within s̄-decile); K05-existing-feature duplicate block (expected γ ≈ 0).
* **Negative controls.** Observation-process proxies (counts/last-visit day); noise columns; permuted outcomes (size).
* **Falsification.** D1 is falsified (as a recommendation) if the spike-in power at HR 1.13/SD is < 70% or if permuted/proxy
  controls reject at > 2× nominal rate.
* **CPU / Kaggle.** Minutes on CPU; offline-only analysis (no notebook).
* **Complexity.** ≈ 300–400 lines; no new dependency (numpy/scipy/pandas already native).

## D2 — Interaction-structure identification (candidate after D1)

Hypothesis: the +0.011…+0.014 gain of depth-2 trees over linear/ridge/spline/MLP on the same 39
columns comes from a small set of low-order interactions or thresholds among baseline flags
(site flags, therapy flags, stage, grade, ECOG); a hierarchical (strong-heredity) low-order
interaction model captures it with lower variance than trees, which also frees the ensemble from
the feature-addition tax. Mathematics: Cox/AFT with main effects + pairwise products under a
group-lasso/heredity penalty; ladder depth-1/2/3 trees as the decomposition. Support: events
515, 39 columns → 741 pairwise products: heavy multiplicity, needs ≥ block-wise LRT (D1 machinery).
Confounders: stage/therapy collinearity. Failure: no sparse structure (additive thresholds
suffice → depth-1 ≈ depth-2). Controls: depth-matched permuted-interaction block. CPU: minutes.
Not run here (the three registered specifications were used for the prior-panel pilot; a depth
ladder was registered in v1 and replaced before any model result existed).

## D3 — Joint longitudinal trajectory (existing M25R hypothesis 1 / "M27")

Mechanism plausible, support weak: reliance ≈ 0.005; ECOG unchanged in 80%; QoL two-timepoint;
increment of the rich member not increasing with completeness (`12` §3). Cost: highest
(hierarchical latent trajectory, 1,000+ lines, CPU-heavy), evaluation again at ΔC level. Defer.
Re-prioritise only if D1 finds a state/slope block with q < 0.10 *and* a spike-in power ≥ 70%.

## D4 — Corrected M26 (censoring-weighted Borda, W_ij − W_ji)

Right objective for observed pairs (`07` §2: near-optimal in 86–95% of strongly censored populations), but the attainable
gain at realistic effect sizes is ≤ 0.004 and the penalised fit at n = 779 could not realise even
that (`06`). Would need ΔC-level evaluation → unresolvable. Not recommended as a campaign.

## D5 — Suspend the objective-engineering branch

Adopt as a decision: M19–M21 and M26 are one family with the same outcome; no further objective
or offset tilt unless a block-level likelihood test (D1) first shows non-linear structure that the
current function class cannot express.

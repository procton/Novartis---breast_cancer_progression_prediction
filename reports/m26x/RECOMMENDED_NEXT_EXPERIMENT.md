# RECOMMENDED NEXT EXPERIMENT — Block Information Resolution Study (BIRS)

Proposed milestone label: **M27-BIRS** (proposal only; **not authorized**; AGENTS.md §3/§21 apply: it
needs Architect review and explicit Owner authorization). Authored by the M26X reviewer after the
Phase I freeze (SHA-256 `a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca`).
Self-contained: an implementing agent need not read the other audit reports, but the evidence is
in `05`–`16`. Registry evidence only; nothing here yields a trial or combined score; no leaderboard
number is predicted.

---------------------------------------------------------------------------------------------------
## 1. Exact research hypothesis

Let s̄_i be patient i's cross-fitted baseline score (the out-of-fold REF_K05_P3 ensemble score, §3) and z_i^(b) the
standardised column vector of information block b (§4). For b = 1…8 consider the Cox model

    h_i(t) = h_0(t) · exp( β · s̄_i + γ_b' z_i^(b) ),     β free.

* **H0_b:** γ_b = 0 (block b adds no information about progression beyond what the K05 baseline score already carries).
* **H1_b:** γ_b ≠ 0.

Primary family = the 8 tests b = 1…8, controlled at BH q ≤ 0.10. Secondary estimand: the cross-fitted
incremental concordance ΔC_b (effect size only; never the test). The study answers: *which currently
unused or under-used documented blocks carry information that the K05 baseline provably lacks, and for
which blocks is the registry able to say "no information above hazard ratio 1.13 per SD"?*

Why this is the right question (evidence, abbreviated): the project judged information blocks by ΔC gates
of +0.001…+0.005; at n = 974 these have 11% power at a true ΔC = +0.0026 and 34% at +0.0068 whereas a
nested likelihood test has 54% and 97.5% (`11` §2). Most "negative" information results are therefore
"unresolved". BIRS replaces the decision statistic, needs no new model family, and costs CPU minutes.

## 2. Mathematical derivation

Cox partial likelihood (Breslow ties) for covariate matrix X (n×p), risk sets R(t):
ℓ(θ) = Σ_{i:δ_i=1} [ x_i'θ − log Σ_{j∈R(t_i)} exp(x_j'θ) ].
Fit θ̂ by Newton–Raphson (score U, information I = −∇²ℓ). Null model: X₀ = (s̄); alternative X₁ = (s̄, Z_b).
Likelihood-ratio statistic Λ_b = 2[ℓ(θ̂₁) − ℓ(θ̂₀)] → χ²_{df_b} under H0_b (df_b = rank of Z_b after removing
columns collinear within the block). Under local alternatives Λ_b ≈ χ²_{df}(λ), λ = d · γ'Var(z|s̄)γ with d the number
of events (515); for one standardised column with Var(z|s̄) ≈ 1: λ = 515 γ²; power 0.80 at α = 0.05 needs λ ≈ 7.85,
i.e. γ = 0.123 ≙ **HR = 1.13 per SD** — the design's minimum detectable effect (MDE). Population ΔC at that effect ≈ +0.004…+0.005
(`09`). The conditional-exchangeability null is checked by a *permutation of Z_b within deciles of s̄* (B = 2,000) which preserves the Z–s̄ dependence;
its p-value is the reference when the asymptotic and permutation answers disagree.

Why condition on s̄ and not on X: s̄ is the project's actual baseline predictor; "added information" must mean added to *it*.
A secondary run conditions on s̄ and the 39 compact encoded baseline columns (df inflation reported).

## 3. Required raw data and authoritative source fields

Development population only (974 patients; 515 events; the frozen M3 registry development partition) loaded through
the existing verified loader (`novartis_pfs.m25r_2.context.load_development_base`). The confirmation partition is never
used; the loader returns membership IDs only and none is read.

* Baseline scores: `artifacts/m26/m26-9f176253bdc4dbb4/fold_<seed>_<fold>.json` → `clean_predictions["REF_K05_P3"]` (200 values per
  fold in sorted validation-ID order; verified by `val_membership_sha256`). For each repeat r the patient's score is
  s_i^(r) = Φ⁻¹((rank_i − 0.5)/n_fold) (fold-local probit rank, outcome-free, scale-free); s̄_i = mean_r s_i^(r)
  (each term is out-of-fold for patient i). Also kept: the three per-repeat vectors for the robustness analysis.
  Control: per-fold C of REF_K05_P3 must reproduce 0.6521840059161509 (mean of 15) within 1e-9, else stop.
* Raw fields (documented semantics only; masked codes opaque): `train.csv` (META, METALOC1–6 (binary flags), THERAPY1–4, STAGEINITDAY, CTCSOC_1–17,
  CTCHLG_1–25, SAESOC_1–17, SAEHLG_1–41, MHSOC_*, MHHLG_*, CMATC_*, SAECOUNT, CTCCOUNT); `ECOG.csv` (ECOGDAY, ECOG); `ECG.csv` (ECGDAY, QTCFTIME);
  `VS.csv` (VSTESTDAY, …); `PriorMED.csv` (PTMEDSTARTDAY, PTMEDENDDAY, PTMEDSET, PTMEDBRESP, PTMEDREAS).
  PTMEDNAM, STUDYTYPE, USUBJID, row order, file path and split membership are never predictors.

## 4. Feature construction formulas (8 blocks + controls)

All day variables are days relative to Day 0 and are used only if ≤ 99. Missing values: block-wise median imputation
(medians computed from covariates only — outcome-free) **plus** a 0/1 missing indicator for every column with any
missing value (indicators are counted in df). Every column is z-scored on the 974 patients after imputation.

* **Z1 prior-therapy latest-row panel (6+ind).** Eligible rows: PTMEDSTARTDAY missing or ≤ 99. Latest row L = eligible row with the
  largest finite end ≤ 99 (ties: larger start, then lower row order). tfi_days = −end_L; last_line_duration_days = end_L − start_L (if both
  finite and end_L ≥ start_L); prior_history_span_days = −min(eligible starts); latest_setting = PTMEDSET_L ∈ {1,2,3};
  latest_reason_progression = 1[PTMEDREAS_L = 1] (0 if = 2); latest_response_ordinal = PTMEDBRESP_L ∈ {1…4};
  the last two only if row L's own end is finite and ≤ 99 (P2-style guard).
* **Z2 QTcF change (3+ind).** Baseline = value at the latest ECG record with day ≤ 0; post = records with day ∈ (0, 99].
  q_first = first_post − baseline; q_rel_max = (max_post − baseline)/baseline; q_last = last_post − baseline.
* **Z3 ECOG state (2+ind).** Records with day ∈ [0, 99]: ecog_slope_per30d = 30 · OLS slope (needs ≥ 3 records, else missing);
  ecog_tw_mean = time-weighted mean with last-observation-carried-forward to day 99 (needs ≥ 1 record).
* **Z4 site-count nonlinearity (2).** n_sites = Σ_{k=1..6} METALOC_k; columns: (n_sites − 2)² and 1[n_sites ≥ 3] (the K05 baseline
  contains the count linearly and the six flags; this tests curvature only).
* **Z5 toxicity breadth (3).** n_nonzero_CTCSOC, n_nonzero_CTCHLG, n_nonzero_SAESOC (counts of non-zero category columns; masked categories used only as opaque
  presence indicators; documented as observation-window aggregates).
* **Z6 history/concomitant breadth (3).** n_nonzero_MHSOC, n_nonzero_MHHLG, n_nonzero_CMATC.
* **Z7 therapy × ΔQTcF (2).** THERAPY1 · q_first_z and THERAPY2 · q_first_z (q_first_z = standardised q_first, 0 where missing; H4 exposure-specific).
* **Z8 diagnosis-time nonlinearity (2).** u = log1p(max(STAGEINITDAY-derived days since initial diagnosis, 0)); columns u and u².
* **N1 negative-control acquisition proxies (4).** log1p(#ECOG post-baseline visits ≤ 99), log1p(#VS post-baseline visits ≤ 99),
  log1p(#ECG post-baseline records ≤ 99), last ECOG post-baseline visit day (≤ 99). Expected γ ≈ 0 (registry univariate C 0.496–0.504).
* **N2 permuted copies:** each Z_b permuted within s̄-deciles (one fixed seed per block).

## 5. Temporal eligibility

Single guard function `eligible(day) := day ≤ 99` applied at table-read time; rows with explicit future start (> 99) are removed before any
aggregation; linked response/reason are used only from the latest row and only if its own end ≤ 99 (M25R.2 P2 policy; P1 is the minimum). A unit
test builds synthetic rows with day 100 and asserts zero influence (output identical to the dataset without the row). Development has zero end > 99 rows.

## 6. Missing-data handling

No imputation of outcomes. Covariate imputation as in §4 plus indicators; MAR is not assumed — indicator coefficients are part of H0/H1.
Complete-case sensitivity analysis for each block (patients with all columns observed) reported next to the imputed analysis.

## 7. Preprocessing

Deterministic, outcome-free transforms only (medians, means, standard deviations of covariates; fixed formulas in §4). No selection, no
transformation chosen from outcomes.

## 8. Isolation and governance reading (decision requested)

The screen is an *inferential* analysis on the 974 development patients (all folds' scores are out-of-fold by construction); it makes no predictive-performance
claim. AGENTS.md §6 states that research fitting uses only outer-training data inside the frozen folds. **Architect decision requested:**
confirm that outcome-free preprocessing + a development-wide likelihood test using OOF baseline scores is within §6. If not, the fallback is a
fold-isolated version: within each of the 15 outer folds, fit β, γ on the outer-training patients using *their* OOF scores obtained by an inner cross-fit of the K05 pipeline (≈ 5× CPU,
still < 30 min), and test on the outer validation fold via held-out partial likelihood. The primary analysis below is written to run in both modes (mode flag
`isolation = "development_wide" | "fold_isolated"`). Never used: confirmation partition, hidden test, USUBJID/row order/split membership as predictors.

## 9. Model / objective

Cox partial likelihood with Breslow ties, covariates (s̄, Z_b), no penalty (ridge 1e-9·I only for numerical stability). No hazard family, no
tuning, no trees. Cross-fitted ΔC (secondary): 5-fold × 3 repeats (seeds 2027/2028/2029, *within the development population only*), γ and
all preprocessing refit in each training split, held-out C computed with the official convention on the held-out fold's own score s̄ + γ̂'z.

## 10. Fixed hyperparameters (none learned; all pre-set)

α = 0.05 (marginal), BH q = 0.10 (family), permutation B = 2,000 (seed 20270101 + block index), spike-in B = 500 per block (seed 20270201), spike-in effect HR = 1.13 and 1.20 per SD, CV 5×3, bootstrap B = 1,000 patient-cluster (seed 20261229), Newton tolerance 1e-10, max iterations 50.

## 11. Inference

For each block: Λ_b, df_b, asymptotic p, permutation p (within s̄-decile), profile-likelihood 95% CI for γ (single-column blocks) or the Wald ellipsoid summary (multi-column),
BH q over Z1–Z8, Holm as sensitivity. N1 reported separately (not in the family). Final classification per block: **PASS**, **NO_ADDED_INFORMATION_DETECTED**, **UNRESOLVED** (§21).

## 12. Numerics

Log-sum-exp stabilisation of risk-set sums; step-halving; Hessian condition number reported; drop columns whose variance inflation within the block exceeds 1e4 (recorded);
ties: time-sorted cumulative sums with unique-time grouping (verified against `lifelines.CoxPHFitter(…, ties="breslow")` on synthetic data to 1e-6 in log-likelihood and 1e-5 in coefficients — the
audit prototype achieved LRT 27.095 vs 27.120 on a 974-patient synthetic cohort).

## 13. Pseudocode

    load dev population (974; 515 events) and the 15 REF_K05_P3 OOF vectors
    assert reproduce REF_K05_P3 mean fold C == 0.6521840059 (tol 1e-9)
    s_bar = mean_r probit_rank(fold-local score)                      # outcome-free, out-of-fold
    for b in Z1..Z8, N1:
        Z_b = build_block(b)                                           # §4, eligibility guard §5
        Z_b = impute_with_indicators(Z_b); Z_b = zscore(Z_b)
        fit0 = cox(time, event, [s_bar]);  fit1 = cox(time, event, [s_bar, Z_b])
        LRT = 2*(fit1.ll - fit0.ll); p_asym = chi2.sf(LRT, df)
        p_perm = frac(LRT_perm >= LRT) with Z_b permuted within s_bar deciles (B=2000)
        power_spike = frac(reject at alpha) over B=500 simulated outcomes: draw time from fit0 + HR_spike on a synthetic
                      standardized column that has Z_b's missing-indicator pattern and Var(z|s_bar)  # achieved power on the REAL design
        dC = cross_fitted_delta_C(5x3 CV)  with patient-cluster bootstrap CI
    BH over Z1..Z8; classify; write aggregate JSON/MD (no patient-level rows)

## 14. Matched comparisons

(i) Each Z_b vs its within-decile-permuted copy (N2): the permuted copy must reject at ≈ α (size) — reported as a calibration table.
(ii) A K05-duplicate block (the project's own ECOG baseline/latest/change features already inside K05 re-derived by this code): expected γ ≈ 0, df = 3; must not reject (tests that the offset really absorbs what it contains).
(iii) Reference comparisons are to REF_K05_P3 only (the baseline score itself); no new ensemble is built.

## 15. Negative controls

N1 (acquisition proxies), N2 (permuted blocks), outcome-permutation size check (B = 500 joint permutations of (time, event)), a pure-noise standard-normal 3-column block. If N1 rejects at
q ≤ 0.10 the study is flagged "acquisition-confounded" and no PASS is reported.

## 16. Bounded panel

Exactly Z1–Z8 and N1; no block may be added, split or re-defined after results (any change = new milestone). 8 primary tests, ≤ 31 df in total.

## 17. Synthetic verification (before touching real data)

(a) Cox/LRT vs `lifelines` on 20 synthetic cohorts (|Δℓ| ≤ 1e-6); (b) size: 2,000 null cohorts → rejection 0.05 ± 0.015; (c) power: reproduces the audit table
(`11` §2: 0.54 / 0.975 at γ = 0.08 / 0.14 for 1 df, 120 cohorts); (d) within-decile permutation test uniform p under null; (e) block builders: temporal-guard test (day-100 row), row-order invariance, ID-relabel invariance,
empty/missing tables, no patient IDs in outputs; (f) spike-in recovers a planted HR within ±0.03 log-HR.

## 18. Validation

Primary: LRT. Secondary effect size: 5×3 cross-fitted ΔC with patient-cluster bootstrap CI. Robustness: per-repeat analyses using s^(r) (three LRTs reported, not combined); complete-case analysis;
conditioning on s̄ + 39 compact baseline columns; stratified analyses by schedule-completeness index {0–2} vs {3–4} with a block × stratum interaction LRT (heterogeneity).

## 19. Uncertainty

Profile-likelihood CIs (HR per SD), patient-cluster bootstrap for ΔC (B = 1,000), exact permutation p-values with Monte Carlo SE reported. Bootstrap frequencies are descriptive, not posterior probabilities.
Repeated-fold dependence is acknowledged: all tests use patient-level (not fold-level) data; 974 is the effective n.

## 20. Robustness / transfer statement

Registry only. A PASS says "this block has information about progression beyond the K05 score in the registry"; it says nothing about the trial. Transfer-relevant reports: block coverage, completeness-stratified heterogeneity,
block-removal reliance (existing arrays). No hidden-test statistic is used or inferred.

## 21. Acceptance gates (fixed before results; no post-result weakening)

* **PASS_b:** BH q_b ≤ 0.10 **and** permutation p_b ≤ 0.02 **and** cross-fitted ΔC_b point ≥ +0.002 **and** complete-case sign agrees **and** N1 q > 0.10.
* **NO_ADDED_INFORMATION_DETECTED_b:** q_b > 0.10 **and** achieved spike-in power at HR 1.13/SD ≥ 0.80 (statement limited to effects ≥ HR 1.13/SD).
* **UNRESOLVED_b:** otherwise (including spike-in power < 0.80).
* Study-level success: the *calibration is valid* (size 0.05 ± 0.02 on permuted blocks and N1; spike-in power ≥ 0.80 for ≥ 5 of 8 blocks). Study-level outcome is reported regardless of how many blocks PASS.

## 22. Stop conditions

REF_K05_P3 reproduction failure (> 1e-9); any synthetic verification failure; an eligibility-guard violation; N1 q ≤ 0.10; size outside 0.05 ± 0.02 on the outcome-permutation check;
Newton non-convergence in > 1% of permutations; CPU > 1,800 s; RSS > 2 GiB; three consecutive implementation failures (AGENTS §21). Do not weaken any threshold.

## 23. CPU / memory

Estimated < 10 CPU-minutes (one Cox fit ≈ 3 ms at n = 974; 8 blocks × 2,000 permutations + 500 spike-ins + CV), ≤ 2 threads, peak RSS < 1 GiB. No GPU, no new dependency (numpy, scipy, pandas, lifelines are already native).

## 24. Source modules (to be created, none exist yet)

`src/novartis_pfs/m27_birs/{config.py, blocks.py, offset.py, cox_lrt.py, permutation.py, spikein.py, crossfit.py, runner.py, verification.py}`,
`tests/test_m27_birs_{numerics,blocks,isolation,evidence}.py`, `configs/m27_birs.json` (all constants of §10 and the block formulas hash-pinned), `scripts/run_m27_birs_verification.py`.
No change to K03/K04.1a/K05 code, tests, notebooks, governance documents or registries.

## 25. Evidence reports

`reports/M27_BIRS_block_information_resolution.md`, `reports/m27_birs_synthetic_verification.json`, `reports/m27_birs_block_results.json`, `reports/m27_birs_power_calibration.json`,
`reports/m27_birs_negative_controls.json`, `reports/m27_birs_protected_evidence.json` (hash-only). All aggregate-only; no patient IDs, scores or outcomes.

## 26. Deployment implications

None automatic. A PASS block is a *nomination* for a later, separately authorised integration milestone via low-variance routes (extra columns for the linear rank component;
or a cross-fitted stage-2 correction), with the same likelihood-based test as the gate. K03/K04.1a/K05, notebooks and the release registry are untouched; Kaggle Native Runtime First unaffected.
If all blocks are NO_ADDED_INFORMATION_DETECTED the research branch "more registry information" should be closed with a quantified statement and effort redirected (e.g., robustness stress documentation).

## 27. Why this beats the alternatives

* **vs M27 joint longitudinal trajectory (existing roadmap):** the registry premise is weak (longitudinal reliance ≈ 0.005; ECG/QoL ≤ 0.0014; 80% unchanged ECOG; rich-member increment *not* increasing
  with completeness), engineering cost is the highest on the list, and its evaluation would again run on ΔC gates with MDE above the effect. BIRS tests the *premise* (is there longitudinal-state
  information beyond K05?) at the cost of minutes and tells the Architect whether M27 deserves to exist.
* **vs corrected M26 (censoring-weighted Borda):** attainable gain ≤ 0.004 even when specified and estimated perfectly (`07`); unresolvable by the validation machinery.
* **vs another information injection into locked trees:** tree-level injection carries an apparent dilution cost (−0.006 for a noise-only 6-column block; single control) and a component-level MDE ≈ 0.012–0.015.
* **vs doing nothing:** the research programme's central uncertainty — "lack of evidence vs evidence of absence" — is addressed directly.
Principal risks: the offset s̄ absorbs most information (then the answer is a clean, useful "no"); the development-wide analysis reading of AGENTS §6 (decision requested above); false positives from acquisition
confounding (N1/N2 guard); power for multi-df blocks is lower (reported per block, not assumed).

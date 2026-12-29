# M27A — Block Information Resolution Study: Statistical Engine, Inferential Validity and Synthetic Calibration

**Principal status:** `M27A_CALIBRATED_METHOD_IDENTIFIED_PENDING_REVIEW`
**Starting checkpoint:** `fe16d72224d4de3d791a4016d3ff6baf12f00451`
**Config file SHA-256:** `f07879971b20f54dbe9bf4cc6260cdd23331d4e6f76baff2e3f1c405ec0fa46d`
**Config canonical SHA-256:** `611d59330c9ef80b068d9a5d409498100618e3386d710ac623229e9a053d2e58`
**Experiment fingerprint:** `e69ec1d1734c3a13ea21fbf78f4941d7d2a964a55f7d31b80758762e224aac5d`
**Implementation combined SHA-256:** `1b5224a4e7cac62e8b538caccc0570f0e6c95133e7a08e54c6ecf4d7f2233ad9`

**Scope:** synthetic-only statistical/engineering calibration. No real-patient BIRS screening, no new real-patient model fitting or OOF hypothesis analysis, no confirmation/hidden-test/full-data access, no external data, no new dependencies, no GPU/CUDA, no notebook, no Kaggle execution, no submission, and no M27B execution. The M26X audit artifacts were preserved byte-for-byte (37/37 hash-verified).

## 1. Mathematical specification and estimands

The full Stage A specification is `reports/m27a_statistical_specification.md` (sections A–N plus theoretical barriers). The primary estimand is the model-conditional block log-hazard parameter vector `gamma_b` in `h(t | S,Z) = h0(t) exp(beta S + gamma_b' Z_b)` with `beta` freely estimated; the invariant finite-dimensional summary is `tau_b^2 = gamma_b' Cov(Z_b | S) gamma_b`. Conditional log-hazard association, incremental predictive information, held-out ranking improvement, competitive value under shift and clinical usefulness are kept distinct. `H0_b: gamma_b = 0` is not the stronger statement that `T` is conditionally independent of `Z_b` given `S` under all function classes.

## 2. Locked configuration and simulation registry

- Configuration: `configs/m27a_birs_statistical_engine.json` (f07879971b20f54dbe9bf4cc6260cdd23331d4e6f76baff2e3f1c405ec0fa46d); canonical 611d59330c9ef80b068d9a5d409498100618e3386d710ac623229e9a053d2e58; fingerprint e69ec1d1734c3a13ea21fbf78f4941d7d2a964a55f7d31b80758762e224aac5d; implementation 1b5224a4e7cac62e8b538caccc0570f0e6c95133e7a08e54c6ecf4d7f2233ad9.
- Synthetic population calibration (separate calibration population n=4000): shape 1.2, theta 0.580187, Weibull scale 900.00 days, exponential censoring scale 1076.64 days, achieved event fraction 0.52850, censoring fraction 0.47150, baseline C 0.64994 (continuous control 0.64986), event-tie rate 0.76348.
- Evaluation sample summary (first assessed replicates, independent seed streams): n=974, event fraction mean 0.53277, censoring fraction mean 0.46723, baseline C mean 0.65313, comparable pairs mean 247418.1, mean abs feature-baseline correlation 0.0278, missingness mean 0.0000.
- Scenario registry, seeds, replication counts, cardinality and deterministic/volatile separation are in `reports/m27a_simulation_registry.json`; all scenario replication counts are reported with valid/failed counts and Wilson 95% Monte Carlo intervals.

## 3. Independent numerical verification

- `reports/m27a_numerical_verification.json`: **PASS** (19 checks; failed: []).
- Verified scalar event-by-event Breslow oracle vs vectorized Breslow likelihood/gradient/information on tied-event fixtures; analytical gradient/Hessian vs central finite differences; nested LRT monotonicity and rank-difference df; constant/duplicate/near-collinear handling; all-censored/zero-event rejection; sparse events; tied events; same-day event/censor risk-set and C-index conventions; row-order/ID-relabel invariance; large linear-predictor stability; nuisance-adjusted efficient-score Schur formula and secondary Wald; independent scalar/vectorized Efron sensitivity; and lifelines coefficient comparison strictly on no-tied-event data (tolerance 1e-5).
- Precision limits are documented in the numerical verification report; mandatory numerical failure would block scientific calibration. Lifelines is not used as a tied-event Breslow oracle because its default tied-event likelihood is Efron.

## 4. Core null calibration

- N0 oracle independent Gaussian null (Method A, 2000 valid): type-I error **0.0545** (95% Wilson CI 0.0454–0.0653); decision `PASS_CALIBRATED`.
- N1 correlated redundant null r=0.5 (Method A, 600 valid): type-I error **0.0600** (CI 0.0437–0.0819); decision `INCONCLUSIVE`.
- Null families N0–N8 are reported in `reports/m27a_null_calibration.json`: N1 correlations 0/0.5/0.8; N2 block dims 1/2/4/8; N4 independent/MAR-severity/MAR-treatment missingness with median imputation and indicators counted in effective df; N5 covariate-dependent censoring; N6 non-proportional baseline sensitivity; N7 nonlinear baseline with quadratic calibration control; N8 acquisition-sensitive negative controls classified as pure nuisance, severity-correlated, censoring-informative or omitted-information recovery. N5/N6/N7/N8 are explicit assumption/misspecification diagnostics and are not all labeled false positives when a misspecified baseline is the cause.
- Secondary anomaly investigation (exploratory, does not alter locked decisions): locked 400-replicate N2 dim2 point estimate 0.0850 was flagged `FAIL_ANTICONSERVATIVE`; a fresh-seed 2,000-replicate follow-up recorded in the null report gave 0.0525 (95% Wilson CI 0.0436–0.0632), consistent with Monte Carlo fluctuation in a secondary family; locked result remains disclosed.

## 5. Cross-fitting and Method B/C/D results

- N3 estimated cross-fitted baseline (Method A oracle baseline, 1000 valid): type-I error **0.0440**, decision `PASS_CALIBRATED`.
- Method B pooled repeated cross-fitted baseline LRT (1000 valid): type-I error **0.0440** (CI 0.0329–0.0586), decision `PASS_CALIBRATED`. Diagnostic only; no assumption of chi-square validity.
- Method D predeclared 50/50 sample-split nested Cox LRT with training-only nuisance fitting (1000 valid): type-I error **0.0490** (CI 0.0373–0.0642), decision `PASS_CALIBRATED`. Secondary efficient score and all effective-rank/condition diagnostics are recorded in the per-replicate summaries.
- Method C strict nested cross-fitting (3 repeats × 5 outer × 3 inner folds, 200/200 replicates, all-complete=True): mean held-out partial log-likelihood improvement -0.128499, mean held-out ΔC -0.000602, fraction replicate means positive LL 0.1600, ΔC 0.2300. No naive chi-square on held-out LL; repeated folds not independent; per-fold event-level/risk-set contribution summaries and vector fingerprints recorded.
- The full cross-fitting report is `reports/m27a_crossfit_calibration.json`; Method B remains a rejected/diagnostic method if miscalibrated, and Method D is the predeclared preferred candidate subject to the calibration decision.

## 6. Conditional permutation validity

- `reports/m27a_permutation_diagnostics.json` evaluates unconditional row permutation, within-score-decile row permutation and known-conditional resampling (true synthetic conditional law only) across pure null, r=0.8 strong correlation, correlated 4-column block, nonlinear dependence, covariate-dependent censoring and MAR missingness. Joint row-level complete-block permutation is used; finite p uses `(1 + #(T_perm >= T_obs))/(B+1)` and never reaches zero. Preservation of baseline-block association, within-block covariance, missingness patterns, rejection rates and Monte Carlo uncertainty are reported.

## 7. Empirical power and minimum detectable effects

- `reports/m27a_power_analysis.json` contains the 500-replicate oracle grid (dims 1/2/4/8 × effects 0, 0.05, 0.08, log(1.13), 0.14, 0.20), Method D reference cells (500 replicates at effects 0 and log(1.13)), eight signal-pattern diagnostics, analytical noncentrality benchmarks and 80%-power MDE estimates with uncertainty notes.
- Analytical reference check at gamma=log(1.13), d=515: df 1/2/3/6/8 computed power values are 1:0.7921, 2:0.6994, 3:0.6351, 6:0.5118, 8:0.4586. These approximate the supplied references and are not required empirical outcomes; HR 1.13 is not a universal threshold.
- Analytical 80% MDE (log-HR per conditional SD, d=515): df 1/2/3/6/8 = 1:0.1235, 2:0.1368, 3:0.1455, 6:0.1626, 8:0.1708. Empirical grid-based MDEs are reported with interpolation status and MC uncertainty in the JSON.
- Effects reported: conditional rather than marginal feature variance, censoring (~29% reproduction vs ~47% realistic), missingness, estimated vs oracle baseline, effective df, multiplicity and correlated blocks.

## 8. Multiple-testing error control

- `reports/m27a_multiple_testing.json`: eight-block family under global null, one active, two correlated active, mixed active/redundant and correlated null/strong dependence, evaluated for unadjusted α=0.05, BH q=0.10, Holm α=0.05 and BY q=0.10. Metrics: marginal FPR, FWER, empirical FDR (expected FDP and ratio), FDP quantiles, TPR, P(any active detected), false redundant declaration. Marginal p-values must be calibrated first; applying BH cannot repair invalid marginals.

## 9. Evidence of absence

- `reports/m27a_equivalence_assessment.json`: one-dimensional CI coverage, TOST at prespecified material margin 0.10 log-HR per conditional SD (about HR 1.105; design-specific, not universal), and a quadratic conditional-variance summary `tau^2 = gamma' Cov(Z|S) gamma` with bootstrap confidence bounds for multi-column blocks (dims 1/2/4). A classification of `MATERIAL_EFFECT_EXCLUDED` is emitted only when TOST/one-sided confidence exclusion is established; otherwise the result remains `INFORMATION_UNRESOLVED`/independent null-test status. Absence is never inferred from p>0.05, q>0.10, C-index failure or simulated power >80%.

## 10. Likelihood versus concordance

- `reports/m27a_likelihood_vs_concordance.json`: independently written synthetic code (no import of Claude's diagnostic script) reproduces the simplified ~29% censoring diagnostic and compares it with realistic ~47% censoring at n=974. For each effect size it reports nested LRT power, efficient-score power, sample-split nested LRT power, apparent ΔC with paired bootstrap CI, 5-fold cross-validated ΔC with paired bootstrap interval, held-out partial log-likelihood improvement and population ΔC at n=4000 (3 replicates). Statistical sensitivity, predictive usefulness, practical gain, false-positive control and computational feasibility are reported separately.

## 11. Explicit disagreements with Claude's proposal

See `reports/m27a_claude_proposal_reassessment.md` for the full point-by-point assessment. Principal corrections: pooled cross-fitted LRT is not automatically chi-square; within-decile permutation is not exact and is not valid under strong conditional dependence/censoring/missingness; BH cannot repair invalid marginal p-values; HR 1.13 and spike-in power do not establish absence; a fixed +0.002 ΔC gate conflates information with ranking gain; lifelines tied-event default is Efron not Breslow; calibration 0.05±0.02 is too loose and lacks precision rules; repeated folds are not independent; acquisition proxies are not automatically valid negative controls; M27B block construction requires temporal/structure/hierarchy corrections.

## 12. Preferred statistical method and remaining theoretical limitations

- Preferred candidate: **Method D — predeclared sample-split nested Cox inference with training-only isolation**, calibration decision `PASS_CALIBRATED`. It has a defined model-conditional estimand, respects training-only preprocessing, uses an unpenalized Breslow LRT with rank-difference df, and admits justified CI/TOST assessments. Its costs are reduced power from using only the held-out evaluation partition, split variability, and the need for an Architect-approved split regime; residual baseline misspecification remains a model-conditional limitation. No method can resolve informative censoring/MNAR, arbitrary conditional-independence alternatives, cross-fitting reuse without stronger asymptotic theory, arbitrary transportability, or clinical utility from synthetic simulations. See §4 of `reports/m27a_statistical_specification.md`.
- Proposed future M27B protocol (design only, not executed): `reports/m27a_proposed_m27b_protocol.md` covers the eight corrected Z1–Z8 blocks, hierarchy, temporal P1/P2 policy, fold-local preprocessing, matched reference `REF_K05_P3` clean primary 0.6521840059161509, separate information/competitive statuses, no fixed +0.002 C gate, ECOG representation-sufficiency control and acquisition-confounding diagnostics.

## 13. Runtime, resources and reproducibility

- CPU-only single-thread workers. Initial complete full calibration run: 3090.74 s wall, peak RSS 262,940 KiB; subsequent correction/report passes: 166.13 s, 14.43 s and 5.89 s (final checkpoint-resumed report pass 5.89 s; peak RSS 152,288 KiB); cumulative measured scientific wall 3,277.19 s (<5400 s budget), cumulative peak RSS 262,940 KiB (<2 GiB target / 3 GiB ceiling). Full local regression suite: 952 passed, 0 failed, 0 skipped, 0 deselected in 344.33 s (GNU wall 5:44.84; max RSS 433,544 KiB; CPU-only). Volatile timings are isolated in `reports/m27a_runtime_resources.json`; deterministic scientific reports exclude runtime values. Private checkpoints are under ignored `artifacts/m27a/` with checksum/identity validation.
- Evidence paths: `reports/m27a_numerical_verification.json`, `reports/m27a_simulation_registry.json`, `reports/m27a_null_calibration.json`, `reports/m27a_crossfit_calibration.json`, `reports/m27a_permutation_diagnostics.json`, `reports/m27a_power_analysis.json`, `reports/m27a_multiple_testing.json`, `reports/m27a_equivalence_assessment.json`, `reports/m27a_likelihood_vs_concordance.json`, `reports/m27a_method_comparison.csv`, `reports/m27a_proposed_m27b_protocol.md`, `reports/m27a_protected_evidence.json`, `reports/m27a_runtime_resources.json`, `reports/M27A_statistical_engine_and_calibration.md`.
- Limitations: synthetic data-generating mechanisms, fixed finite scenario grid, Monte Carlo uncertainty, model-conditional null, repeated-fold dependence, no trial or clinical validation, no real-patient BIRS analysis; no claim of universal validity from limited simulations. No automatic promotion; M27B and any Kaggle notebook/submission remain unauthorized. Stop after M27A and await Architect review and separate Owner authorization.

# Proposed M27B Protocol — Block Information Resolution on Development Registry (DESIGN ONLY)

**Status:** Proposal only; M27B is **not authorized** and was **not executed**. Await Architect review and separate Owner authorization. M27A principal status: `M27A_CALIBRATED_METHOD_IDENTIFIED_PENDING_REVIEW`.

## 1. Scope, data boundary, and reference

- Data: only the frozen 974-patient M3 registry **development** partition (515 events / 459 censored) with the 15 frozen outer folds. No confirmation, hidden-test, full-data 1,146 refit, external data, notebook, Kaggle execution or submission.
- Matched baseline reference: existing out-of-fold `REF_K05_P3` ensemble score. Historical clean primary reference: `0.6521840059161509`.
- Primary question: for each predeclared documented block `Z1..Z8`, test conditional log-hazard association given the baseline score with a free baseline coefficient. This is model-conditional and registry-only; it does not establish conditional independence in arbitrary function classes, trial transport, competitive gain, or clinical utility.
- Primary estimator/status design: use the M27A-preferred Method D (predeclared sample-split nested Cox LRT with training-only baseline/preprocessing fitting) only if the Architect accepts both the synthetic calibration and a specific split geometry within the development partition. All K05 model fitting, imputation, scaling, spline knots and structural filtering must be fitted on the training partition only. The held-out evaluation partition is never used for preprocessing, model fitting or selection. If the Architect does not authorize the required split/baseline refit, retain likelihood improvement as an exploratory predictive diagnostic only; do not substitute a pooled cross-fitted LRT as if it were automatically calibrated.
- Alternative baseline score reuse: existing cross-fitted `REF_K05_P3` scores are out-of-fold per frozen fold but not independent of all held-out patients in a new sample split; they must not be silently treated as fixed independent test covariates. Any feasibility shortcut requires explicit Architect approval and separate validation.

## 2. Block definitions and mandatory corrections

All Day variables are relative to Day 0 and eligible only if available by Day 99 inclusive; post-Day-99 values, future start dates and outcome information are prohibited. All preprocessing (medians, missing indicators, scaling, spline knots, support filters) is fitted fold-locally; never globally standardize or impute all 974 patients. All blocks are predeclared outcome-free; no outcome-driven feature selection or block splitting.

### Z1 — Prior-treatment chronology
- Use PriorMED documented fields only: opaque class (`PTMEDNAM` 1–6), setting (`PTMEDSET` 1–3), response (`PTMEDBRESP`), reason (`PTMEDREAS`), start/end days, duration, and time since latest eligible end.
- Apply the accepted M25R.2 temporal contract: P1 is the **minimum mandatory** fail-closed guard (reject explicit future starts; reject future ends with linked fields; preserve records with missing dates only as documented). Use the conservative **P2** linked-field policy by default for future design: retain linked response/reason only when the same course has finite `start <= end <= 99`; otherwise mask the linked fields while preserving class/setting/start/end as eligible. Exclude unverifiable linked fields where timing provenance remains inadequate. P3 linked exclusion is a sensitivity analysis. No retrospective K05 change.
- Do not infer named masked identities, line numbers, or treatment completion. Do not select a row by raw row order or arbitrary tie-break. For multiple eligible courses, define deterministic outcome-free summaries (for example latest completed end day, median/total duration, history span, and explicit ambiguity flags); if tied dates cannot be resolved from documented fields, aggregate symmetrically or mark ambiguous/missing rather than using row order. Preserve structural missingness and absent-record semantics.
- Columns: eligible course recency/TFI, duration/span summaries, current/latest setting, completed-response/reason indicators under P2, record availability and ambiguity indicators (counted in df). No arbitrary "latest row" tie-break.

### Z2 — QTcF changes
- Baseline = latest valid ECG QTcF value on a day `<= 0` (same-day continuous conflict policy deterministic median or ambiguous missing, never row-order); post = eligible records on days `(0,99]`. Compute first-post minus baseline, max-post minus baseline, relative maximum change and last-post minus baseline, each with explicit missing indicators.
- Preserve structural missingness (absence of baseline/post ECG is distinct from zero change). No post-Day-99 ECG values. No imputation of outcomes; fold-local median imputation and training-only scaling for numeric columns; indicators counted in df.

### Z3 — ECOG dynamics
- Eligible ECOG records on days `[0,99]`. Predeclare slope per 30 days (needs at least 3 distinct valid days, else missing), observed-window time-weighted mean/area normalized by documented observation span, variation and change features.
- Do **not** use last-observation-carried-forward (LOCF) to Day 99 unless explicitly justified and compared with a matched non-LOCF control; exclude LOCF from the primary representation. Preserve missingness and structural observation availability. Do not interpret visit frequency as biological status; include acquisition diagnostics separately.
- Treat existing ECOG features already represented in K05 as a **representation-sufficiency control**, not as a guaranteed null: a duplicate/latest ECOG block should be mostly absorbed by the baseline score, but residual mismatch can reveal baseline-model limitations. Evaluate it conditional on the same baseline score without assuming its coefficient is exactly zero.

### Z4 — Metastatic burden nonlinearity
- Documented metastatic indicators `METALOC1..METALOC6` only; no inference of masked anatomical identities. The K05 baseline already contains the linear site count and six flags. Test hierarchical nonlinear/curvature directions: centered squared count, threshold indicators at >=3 sites, and an explicit low-dimensional spline if prespecified; include main linear count in the hierarchy. No post hoc threshold tuning; sparse support reported.

### Z5 — Toxicity breadth
- Documented observation-window CTCAE Grade >=3 aggregates and opaque category slot presence: counts of nonzero CTCSOC/CTCHLG and SAESOC slot sets, plus documented `CTCCOUNT`/`SAECOUNT`. Preserve missing vs known-zero and pruned/unavailable detail semantics; do not infer individual grades, onsets or masked category identities. Toxicity breadth can reflect documentation/monitoring intensity; report acquisition stress diagnostics separately and do not call it a pure biological negative control.

### Z6 — Medical history and medication breadth
- Counts of nonzero MHSOC/MHHLG and CMATC slot sets preserving structural zero-support slots and missingness semantics; no masked-code mapping or identity inference. Hierarchical aggregate counts + missing/availability indicators. Treat as documentation-sensitive; use acquisition diagnostics and explicit control blocks.

### Z7 — Therapy-by-QTcF interactions
- Predeclare hierarchy: main effects for documented `THERAPY1..THERAPY4` indicators and QTcF change main effect must be in the model before interaction terms; test a bounded, predeclared interaction block (e.g., protocol-relevant therapy indicators multiplied by fold-locally standardized QTcF change). No arbitrary treatment-completion inference, no masked names, no global standardization; fold-local scaling and imputation only. Report interaction block conditional on the main-effect hierarchy.

### Z8 — Diagnosis-time nonlinearity
- Use documented `STAGEINITDAY` timing to construct time since initial diagnosis relative to Day 0/landmark, restricted to values available through Day 99; no future dates. Preserve missing/stage-unavailable semantics. Predeclare a hierarchical low-dimensional smooth representation: linear term in the baseline hierarchy plus centered quadratic and/or a small prespecified natural spline (knots fixed from training distribution only), with no extrapolation beyond supported range. No row-order tie-breaks and no global standardization.

## 3. Preprocessing, isolation and structural rules

- Every fold/training split instantiates fresh preprocessing: median/missing indicators, mean/SD scaling, support checks, duplicate/constant/linear-dependence filtering, spline knots, and rank transformations fitted only on training rows. Validation rows never change fitted parameters.
- Deterministic structural rank rules are outcome-independent: retain columns in declared order; reject constant/duplicate/exact linear-dependence directions; report every excluded direction and nominal df as difference in identifiable rank. Near-collinearity diagnostics (VIF/condition number) are reported; no outcome-based column dropping. Penalized fits, if any sensitivity is authorized, must not be reported as classical Wilks inference.
- No `USUBJID`, row order, file path, split membership, `PROGRESS`, `PROGRESSDAY` or `STUDYTYPE` as predictors. No confirmation or hidden-test access. No real-patient BIRS screening is performed in M27A.

## 4. Inference, multiplicity and uncertainty

- Primary Method D: unpenalized Breslow nested Cox LRT on the held-out evaluation partition with free baseline coefficient; df = effective rank difference; secondary efficient score statistic `Q = U_Z' I_eff^-1 U_Z` with `I_eff = I_ZZ - I_ZS I_SS^-1 I_SZ`; Wald diagnostic only. Report non-convergence, separation, sparse support, exclusions and condition numbers.
- If Method D fails calibration or the required split is not authorized, do not promote pooled cross-fitted LRT or within-decile permutation as exact inference; report exploratory diagnostics only.
- Multiplicity: predeclare BH q=0.10 for the 8-block family only if marginal p-values are calibrated; Holm alpha=0.05 controls FWER more conservatively; BY q=0.10 is dependence-robust sensitivity. Evaluate and report the entire procedure, including FDR/FWER, empirical FDP, TPR, any-active probability and false redundant declarations, with uncertainty. Never assume BH repairs invalid marginal p-values.
- Conditional permutation: joint row-level complete-block permutation only, finite p `(1 + #{T_perm >= T_obs})/(B+1)` never zero; within-decile permutation is a diagnostic, not certified exact. Known conditional resampling only where a conditional distribution is justified. Report Monte Carlo error.
- Baseline score uncertainty/cross-fitting dependence and repeated folded scores must be disclosed; patient-level uncertainty is not created by multiplying folds.

## 5. Decision language (do not conflate)

**Information status** (per block):
- `INFORMATION_DETECTED`: calibrated Method D marginal p meets the predeclared error threshold (and multiplicity procedure supports it), with model diagnostics and acquisition/sensitivity checks reported. This is registry conditional information, not trial transport or clinical utility; no fixed `+0.002` C-index improvement is required.
- `INFORMATION_UNRESOLVED`: test not calibrated/insufficient precision, non-rejection without equivalence, or sensitivity/multiplicity ambiguous.
- `NO_MATERIAL_INFORMATION_SUPPORTED`: only if a prespecified equivalence/confidence-region procedure excludes the material effect margin with adequate uncertainty control. Never infer from `p>0.05`, `q>0.10`, failure to improve C-index, or simulated power alone.

**Competitive status** (separate, requires separate authorization):
- `COMPETITIVE_GAIN_SUPPORTED`, `COMPETITIVE_GAIN_UNRESOLVED`, `COMPETITIVE_GAIN_NOT_SUPPORTED`, based on matched held-out ranking performance against `REF_K05_P3` and predeclared practical uncertainty; no automatic promotion, no fixed C gate for information detection, and no claim about trial performance. Acquisition proxies are confounding diagnostics, not automatically valid negative controls; include genuine synthetic/permuted noise controls and justified conditional-null controls.

## 6. Estimated computational cost (design estimate)

M27A synthetic calibration measured `3090.74` s wall for the initial complete full engine/null/permutation/power/multiplicity/equivalence/concordance study with peak RSS `262940` KiB on CPU-only single-thread workers; cumulative measured scientific wall including correction/report passes was `3277.19` s (<5400 s budget; final checkpoint-resumed report pass 5.89 s). For M27B, assuming an Architect-approved predeclared sample split and training-only refit: preprocessing for 8 blocks is negligible; Cox LRT fits on ~487 test patients for 8 blocks are CPU-seconds; the dominant cost is refitting the baseline model/pipeline on the training partition (for a complex K05-like ensemble this is expected to be minutes to tens of CPU-minutes, to be measured by a separate authorized preflight, not run here). Peak RSS target remains ≤2 GiB, hard ceiling ≤3 GiB, scientific wall budget ≤5400 s; no GPU, new dependency, notebook or submission. No M27B execution is authorized by M27A.

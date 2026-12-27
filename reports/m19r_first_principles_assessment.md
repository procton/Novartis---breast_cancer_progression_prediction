# M19R Pass 1 — Independent first-principles assessment

**Review checkpoint:** `420dc358df2f39eedf933748a308c570778efd76`  
**Pass status:** frozen before systematic Pass-2 review of campaign implementations and candidate rankings  
**Population for any subsequent diagnostics:** frozen 974-patient development partition only  
**Execution constraint:** review/diagnostics only; no new model fitting, optimization, notebook generation, or submission

## 1. Blinding and evidence visible before this assessment

This is not a completely blinded assessment. Mandatory reading of `AGENTS.md`, `README.md`, and `docs/VALIDATION.md` exposed several historical headline results, including the K03 reference score and some negative campaign conclusions. Before systematically reviewing campaign implementations, configurations, candidate rankings, or the public notebook, I read the competition/schema contracts, official metric wrapper, original M2 data/survival/longitudinal audits, and raw schemas. The hypotheses below are therefore **initial first-principles hypotheses with incomplete blinding**, not independent confirmatory evidence.

Directly reviewed for Pass 1:

- `docs/COMPETITION.md` (entire file).
- `docs/DATA_SCHEMA.md` (entire file).
- `AGENTS.md` sections 1–9 and subsequent milestone governance supplied in the task context.
- `src/novartis_pfs/validation/metric.py` (entire file).
- `reports/m2_survival_audit.json` (entire file).
- `reports/m2_longitudinal_audit.json` (initial detailed table/measurement audit; aggregate coverage and semantics).
- `reports/m2_feature_space_manifest.json` (candidate semantics and acquisition-proxy warnings).
- Raw headers of `data/train.csv` and all eight training supplementary tables, without inspecting test outcomes or confirmation membership.
- `README.md` and `docs/VALIDATION.md`; these exposed historical results and are recorded as blinding limitations.

The expected Git checkpoint matched exactly, the worktree was clean, and the third-party notebook SHA-256 matched `6c4853ff2fc67a0dcab6cc63366caf7c18c8ae9fc8f1029c7b06d02c4a2ec076`.

## 2. What the competition actually asks

For each study population separately, the model must order patients by documented progression time after a Day-99 landmark, conditional on remaining in the risk set (`PROGRESSDAY > 99`). The prediction is a relative risk score, not a calibrated progression probability or an estimated event day. Harrell concordance uses only comparable event-anchored pairs, with tied risks receiving half credit. The final score is the unweighted arithmetic mean of trial and registry concordance, not a sample-size-weighted pooled concordance.

Consequences:

1. Only ordering within each study matters; cross-study ordering and calibration do not directly affect the metric.
2. `PROGRESSDAY` and `tau = PROGRESSDAY - 99` induce identical order and ties. Absolute times must be used for official scoring, but landmark-relative times are mathematically valid for model targets.
3. A model can improve likelihood or survival-curve calibration while worsening concordance. Objective choice must be judged by development concordance and mechanism, not by likelihood alone.
4. Equal study weighting makes unobserved trial performance half of the deployment objective. Registry CV cannot estimate it, and excellent registry discrimination is neither necessary nor sufficient for excellent trial discrimination.
5. The target is not ordinary binary progression classification and not regression on fully observed event times. Censoring must affect the training objective.
6. Early event pairs and late event/censor pairs enter according to the observed censoring distribution. Harrell C is therefore a censoring-weighted functional, not a uniformly weighted ranking of latent progression times.

## 3. Information that should theoretically contribute

### Baseline disease burden and prognosis

- Documented age group, menopausal status, initial and baseline stage, metastatic indicator and anonymous metastatic-site pattern, histologic grade, and anonymous receptor-slot pattern.
- Current endocrine/chemotherapy classes. These may encode both treatment and clinical selection; associations are prognostic, not causal.
- Prior treatment setting, anonymous class sequence, documented best response/reason where available, treatment-free spacing, prior radiotherapy location (only its explicitly documented categories), surgery timing/residual status, and record completeness kept distinct from clinical absence.

### Early on-treatment state and trajectory

- Baseline and Day-99 ECOG, including whether deterioration occurs early or late.
- Weight, blood pressure, heart rate, ECG intervals, global health/function/symptom scores, and their actual-time trajectories.
- Between-patient level differences may be more reliable than noisy two-point slopes. Nonlinear trajectories, variability around a trend, and cross-channel coherence could add information beyond baseline/latest/change summaries.
- Observation timing and frequency are potentially informative about clinical monitoring but are also highly domain-sensitive; they must not be silently equated with physiology.

### Early safety and concomitant clinical context

- `CTCCOUNT`, `CTCSOC`, and `CTCHLG` encode documented observation-window Grade >=3 adverse-event burden and anonymous category counts. They may capture treatment tolerance and emerging risk, but also surveillance and coding intensity.
- Serious adverse events, medical history, and concomitant medications offer burden and comorbidity information. Anonymous category slots can be used as anonymous indicators/counts, never assigned invented clinical identities.
- The joint pattern of toxicity, dose-treatment class, prior therapy, ECOG, and QoL may matter more than marginal block ablations suggest.

### Statistical structure of the observed endpoint

- Event and censoring times have very different distributions (M2 aggregate audit: median 553.5 versus 1424 days on all labeled data, reported here only as historical context, not new analysis).
- Assessment schedules can interval-censor or coarsen documented progression. Observed ties and censoring determine which pairs are scored.
- A predictor of follow-up/censoring can improve observed concordance without representing biological progression. Such signal may not transfer across studies.

## 4. Properties likely to dominate achievable ranking performance

1. **Strong but coarse baseline case-mix.** Stage, metastatic burden, ECOG, age, grade, and treatment selection may separate broad risk groups. Much of the C-index could come from cross-subpopulation pairs rather than fine within-subgroup ordering.
2. **Limited residual signal after coarse stratification.** Once major baseline risk groups are known, early longitudinal and toxicity increments may be small and noisy; many model-family comparisons may be underpowered for 0.001–0.005 differences.
3. **Censoring/case-mix composition.** Harrell C changes with the mixture of patients and observable pairs even when patient-specific hazards are unchanged.
4. **Registry-to-trial shift.** Treatment protocols, visit schedules, documentation, endpoint assessment, and baseline eligibility can alter both predictors and censoring. Acquisition-sensitive gains are especially fragile.
5. **Information ceiling versus model ceiling.** With 974 development patients and anonymous categories, a very large gain is more plausibly explained by underused feature information, a materially different target/representation, or leaderboard sampling/selection than by another small regularization change. This is a hypothesis, not a claim about the achievable ceiling.
6. **Anonymous category sparsity.** Many category slots may have weak individual support but shared low-rank structure. Treating every slot as an independent one-hot variable can dilute information; treating masked identities as clinically known would be invalid.

## 5. Model families I would independently start with today

I would begin with a small set of mechanistically different, strongly regularized models rather than a large algorithm sweep:

1. **Penalized Cox/Efron model** as the transparent partial-likelihood reference, with explicit nonlinear transforms only where clinically motivated.
2. **Discrete-time hazard model on a modest interval grid**, using pooled logistic or Poisson likelihood with exact exposure and censoring. This separates baseline time shape from covariate effects and permits non-proportional hazards and horizon-specific risk summaries.
3. **Exact comparable-pair ranking model** as a metric-aligned linear reference, with a carefully regularized nonlinear extension only if it adds stable information.
4. **Shallow boosted AFT or Cox model** as a nonlinear complement, not as a replacement for censoring-aware evaluation.
5. **A low-capacity joint representation of correlated clinical channels**, if it passes an outcome-independent measurement/reconstruction gate before survival use. Shared information should be separated from schedule/acquisition information.

I would not assume that random forests, foundation models, deep networks, or kernel methods are inherently superior for 974 patients. Any added complexity would need a specific source of new information and a matched simple control.

## 6. Validation design I would independently choose

- Preserve patient-level nested CV and fold-local preprocessing, with fixed paired folds and exact Harrell scoring.
- Use repeated CV for stability, but treat all repeated development outcomes as adaptively reused. Bootstrap intervals quantify conditional patient-resampling variability of fixed OOF predictions, not the full research-selection or refitting process.
- Supplement the primary mean C-index with:
  - comparable-pair decomposition by event/censor status, time gap, and clinical subgroup membership;
  - within-subgroup, cross-subgroup, and case-mix-standardized concordance diagnostics;
  - censoring-weight/IPCW sensitivity analyses;
  - exploratory leave-clinical-subpopulation-out and schedule-shift evaluations, explicitly not independent confirmation;
  - per-repeat and fold-win patterns rather than only an aggregate mean.
- Predefine a minimal meaningful effect for research continuation, but avoid making a large threshold the sole reason to reject a mechanistically distinct, low-cost hypothesis. A small reproducible gain can justify further diagnosis without justifying deployment.
- Do not use synthetic test placeholders or public leaderboard values for any distribution estimate, target inference, weight fitting, or candidate selection.
- Treat trial transfer as fundamentally unvalidated locally. Stress tests are sensitivity analyses, not estimates of `C_trial`.

## 7. Initial underutilized-information hypotheses

These are hypotheses to reconcile against historical work in Pass 2, not claims that they are untested:

- **H-FP1 — Case-mix/pair-decomposition gap:** aggregate C-index hides whether candidate gains arise from broad baseline group separation or clinically useful within-group ordering. A case-mix-aware objective or representation could improve transfer even with similar registry-wide C.
- **H-FP2 — Joint early-treatment state:** toxicity, ECOG/QoL, treatment class, and prior response may interact. Independent block ablations can miss a coherent early health-state signal.
- **H-FP3 — Trajectory shape rather than endpoints:** actual-time functional summaries or latent trajectories may retain signal destroyed by baseline/latest/change features, especially when visits are sparse and noisy.
- **H-FP4 — Non-proportional/horizon-dependent risk:** early post-landmark and late progression may have different predictors. A single global risk score or RMST horizon may not be optimal for the censoring-weighted mixture of Harrell pairs.
- **H-FP5 — Anonymous low-rank category structure:** sparse masked treatment/toxicity/comorbidity slots may share predictive structure without revealing category identities. Pooling them through regularized embeddings or count-set representations could preserve information discarded by independent sparse one-hot features.
- **H-FP6 — Observation/censoring-aware robustness:** separating physiological signal from monitoring/censoring signal may reduce apparent registry performance but improve study transfer. This requires matched controls and cannot be validated as trial performance locally.
- **H-FP7 — Registry-only auxiliary information with safe fallback:** registry-specific ECG or acquisition features might improve the registry half of the official score if used only in a separately justified routing architecture, while trial inference uses a common model. This is technically distinct from using STUDYTYPE as an ordinary predictor and would require explicit governance review; no execution is proposed in this milestone.

## 8. Fragile assumptions to challenge in Pass 2

1. That random registry CV is an adequate proxy for the equal-weight trial+registry deployment objective.
2. That all acquisition/missingness information should be excluded, or conversely that registry gains from it establish clinical signal.
3. That baseline/latest/change aggregation preserves most longitudinal information.
4. That one fixed scalar transformation of each model is a neutral ensemble operation. In-sample ECDF normalization can change relative component spacing and extrapolation behavior even though it preserves each component's training ranks.
5. That equal-weight ensembling is robust merely because weights were not optimized.
6. That likelihood-aligned AFT/Cox models are automatically concordance-optimal.
7. That predeclared stress scenarios reproduce actual trial shift; they test only constructed registry mechanisms.
8. That first-repeat screening or large practical thresholds reliably reject weak-but-real incremental signal.
9. That hundreds of experiments on the same 974 patients retain confirmatory interpretation.
10. That a public-score gap measures a model-quality gap with the same sign on the private leaderboard.

## 9. Questions carried into Pass 2

- Does the deployed architecture lose component ordering or spacing through in-sample ECDF normalization and equal-weight averaging?
- Do existing experiments separate new information from new model families, with matched representations and matched controls?
- Are longitudinal/toxicity/prior-sequence hypotheses adequately rejected, or only tested in one restrictive representation?
- Are there implementation defects in target bounds, censoring, preprocessing support filtering, pair construction, normalization, or dynamic missing-modality behavior?
- Do the public notebook's potentially useful mechanisms differ materially from previous clean experiments, once prohibited masked mappings, transductive ranks, and leaderboard-driven weights are removed?
- Which hypotheses are actually unexplored rather than merely rebranded versions of completed campaigns?

## 10. Pass-1 disposition

No new patient-level calculation or model fitting was performed for this initial document. Pass 2 will independently inspect code and aggregate evidence, recompute bounded development-only diagnostics where needed, and preserve this file unchanged. Any revision will be recorded in the separate reconciliation document rather than editing this assessment retrospectively.

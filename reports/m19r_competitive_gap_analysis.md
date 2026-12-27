# M19R — Competitive gap analysis

## 1. Evidence that can and cannot be used

Owner-reported public values are 0.66 for initial solutions, 0.70 for the current deployment, 0.82 for a previously observed leader, and reportedly 0.73 for the local public notebook. They are contextual only. Public leaderboard covers 35% and private 65%, both stratified by study. Public values cannot be decomposed into trial and registry C-indices, used as labels, or treated as estimates of private performance.

The relevant local contrasts are:

- K03 development registry C **0.649928**;
- K03 independent registry confirmation C **0.605684**;
- K03/K04.1a reported public combined score **0.70**;
- observed leader gap **0.12** in reported public combined score;
- public notebook reportedly 0.73, but its algorithm includes public-score-solved weights and live trial-cohort adaptation.

No local experiment identifies a clean mechanism that explains a +0.12 improvement. That does not prove the gap is unreal or unsurmountable; it means the explanation remains unresolved.

## 2. Competing explanations

### A. Legitimate feature-information advantage

**Plausibility: moderate to high for part of the gap.** Current deployment excludes acquisition features, registry-only QRS/PR, rich toxicity/history patterns, and most joint categorical structure. Baseline features dominate permutation sensitivity, yet their representation is mostly independent slots. A competitor could use legitimate interactions, joint patterns, temporal summaries, or external eligible information more effectively.

Project evidence:

- M10 baseline grouped permutation drop 0.114991;
- M12C toxicity small positive but underdeveloped representation;
- development data contain many joint receptor/metastatic/therapy patterns not explicitly encoded;
- M19R pair analysis shows residual within-stage and short-gap weaknesses.

A large gain from feature information alone is not demonstrated. Broad prior sequence, MH/CM, and many engineered blocks were negative. Any feature-based explanation must identify new structure, not merely more columns.

### B. Model architecture and nonlinear interactions

**Plausibility: moderate.** K03 is only three components; A/B are highly correlated (Spearman 0.9256) and C is linear. More diverse nonlinear models could capture interactions or heterogeneity missed by shallow trees and linear ranking.

Counterevidence: boosted AFT/Cox, kernels, CatBoost/RSF/ExtraTrees, neural/discrete models, foundation models, bagging, stacking, residual learning, and many ensembles were tested with no large clean gain. The remaining model-architecture hypothesis is therefore the **specific interaction** of heterogeneous models/views/objectives, not another generic algorithm. The public notebook supports this as a hypothesis but not as clean evidence.

### C. Clinical heterogeneity and case-mix

**Plausibility: high as an explanation for validation mismatch; unknown as a route to improvement.** Harrell C depends on which pairs exist and their case mix. K03 performs much worse within initial stage IV (0.59939) and on short-gap pairs (0.55920) than below IV (0.66587) or >730 days (0.70730). A population with more favorable case mix can produce a higher score without a universally better model. Conversely, a model specialized for difficult within-group pairs could help if those pairs are prevalent in test.

Local pseudo-domains cannot tell us trial composition or pair distribution. A routing/specialist solution could overfit development subgroups and should not be inferred from public scores.

### D. Censoring and assessment handling

**Plausibility: high as a mechanism affecting scores; uncertain as a source of clean gain.** Event/censor pairs comprise 57.09% of M19R pairs and have concordance 0.68359 versus 0.60546 for event/event. Assessment schedules and follow-up can alter both predictors and the effective metric. Models exploiting registry follow-up may perform differently in trial.

Alternative objectives (AFT, Cox, IPCW, PWE, RMST, martingale) have already been explored with no large improvement. A materially different joint censoring/assessment model remains theoretically possible, but local data cannot validate trial censoring transfer.

### E. Longitudinal representation

**Plausibility: low to moderate after prior work.** ECOG is useful, but M8C.4 fixed windows, M16/M16.1 latent models, and many temporal summaries have not improved K03. Remaining opportunities are compression, coherent-visit interactions, and late-state composites—not another broad trajectory network. These could yield incremental gains but do not currently explain +0.12.

### F. Study-specific distribution shift and registry specialization

**Plausibility: moderate for score differences; unvalidated as an improvement strategy.** Trial and registry have different protocols, QRS/PR support, monitoring, treatment selection, and censoring. A study-routed architecture can preserve a common trial model while using registry-only information. This could improve at most half the combined score if trial predictions/performance remain unchanged.

No clean dedicated registry-specialist experiment was found. M15 only reached a prospective routing assessment after no globally qualified specialist. This is a legitimate remaining hypothesis requiring explicit compliance review, not evidence that study-specific models explain the leader.

### G. Ensembling and normalization

**Plausibility: moderate for small gains, low for +0.12 by itself.** Diverse rank/normal-score ensembles can improve robustness. K03 itself gained +0.007061 over K02. The public notebook uses many families/views/bags, but also cohort ranks and score-derived weights, so its score does not isolate ensembling benefit.

M19R found step-ECDF creates only 375–471 newly tied comparable pairs per component (~0.20–0.26% of pairs). Repair is worthwhile but is unlikely on that evidence alone to explain a very large gap. Learned stacking, bagging, and many fixed additions have produced only small unstable gains.

### H. External information or pretrained models

**Plausibility: possible but unverified.** External data could provide new prognostic signal or better representations. The project's external audits found licensing, endpoint, landmark, overlap, or compatibility barriers. E10 transfer was near chance in source and negative under the strict-common representation. E13 failed qualification. No local evidence supports a particular external explanation, and no external acquisition is recommended without a new eligible, compatible source.

### I. Public leaderboard sampling variation and selection

**Plausibility: material, magnitude unquantifiable.** Public score uses 35% of a finite hidden cohort, with separate study-specific C-indices and pair dependence. Resampling patients changes comparable pairs; there is no simple independent-pair standard error. Multiple submissions and model development against public feedback can produce optimistic public scores that do not persist privately. The 0.82 value may be unstable or unrepresentative, and 0.70 versus 0.73 need not imply a meaningful private gap.

The 0.12 gap is too large to dismiss as noise without calculation, but hidden trial outcomes and pair composition prevent a valid local estimate of its sampling distribution. No claim about competitor conduct is made.

### J. Leaderboard-driven adaptation

**Plausibility: relevant to interpreting the public notebook, not an acceptable project strategy.** The notebook explicitly fits weights from public scores and performs live inferred-score optimization using trial-cohort correlations. Its reported 0.73 therefore cannot be treated as clean survival-model evidence. Similar mechanisms cannot explain scores generally without specific evidence, and no speculation is made about other competitors.

## 3. What project evidence supports most strongly

1. There is **real remaining representation loss**: joint anonymous patterns, sparse-set pooling, step-ECDF ties, and redundant longitudinal features.
2. There is **real objective/case-mix mismatch**: within-stage and short-gap discrimination is materially weaker than aggregate C suggests.
3. There is **no demonstrated large clean gain** from the many model families already tested.
4. The public notebook's architecture contains some legitimate interactions, but its reported score is not clean attribution.
5. The current local validation cannot estimate the actual combined score or trial contribution.

## 4. Is a substantial improvement scientifically plausible?

A substantial improvement is **possible but not established**. It is more likely to require one or more of:

- a genuinely new representation of existing clinical information;
- a better objective for within-group/short-gap pairs;
- a clean multi-family interaction that differs materially from prior components;
- a carefully governed registry-specific specialist;
- or evidence that reported public differences are sampling/selection phenomena.

It is unlikely that another regularization grid, seed ensemble, or generic algorithm will explain +0.12. No theoretical performance ceiling can be estimated from the available data because the noise structure, trial distribution, hidden pair composition, and external information set are unknown.

## 5. Recommended interpretation of the gap

Use the gap as motivation for a small number of mechanism-driven tests, not as a target. The immediate sequence should be:

1. repair/measure normalization and pair-decomposition weaknesses;
2. test a materially different case-mix/short-gap or joint-pattern representation with matched controls;
3. only then consider a narrow clean multi-family or registry-specialist experiment;
4. retain K03/K04.1a unless locked development evidence and deployment governance support a change.

No leaderboard improvement estimate is assigned to any of these steps.

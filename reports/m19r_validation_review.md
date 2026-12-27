# M19R — Validation and experimental-design review

## 1. Overall assessment

The frozen M3 framework is computationally rigorous: exact official metric, patient-level nested folds, fold-local preprocessing, fixed paired comparisons, confirmation-access controls, deterministic fingerprints, and aggregate-only reporting. Its main limitation is inferential rather than software-related: repeated use of the same 974 outcomes across many campaigns has made later “validation” increasingly exploratory, and many negative conclusions depend on one favorable repeat, small effects, and restricted specifications.

K03/K04.1a remain reference solutions. The framework should be preserved, but future research should use fewer, more materially distinct hypotheses and richer error decomposition rather than more first-repeat screening.

## 2. Is random patient-level CV sufficient for the competition problem?

No. Random patient-level CV is appropriate for registry discrimination under approximately exchangeable patient assignment, but the official score is `0.5*C_trial + 0.5*C_registry`, and no trial outcomes exist locally. It cannot measure:

- trial assessment/censoring mechanisms;
- protocol-driven feature availability;
- trial treatment and case-mix differences;
- trial-specific within-group discrimination;
- the official combined score.

Even registry deployment may differ from random CV if sites, calendar time, documentation, or treatment selection shift. Stress scenarios are sensitivity analyses, not trial validation. This limitation should constrain every promotion statement.

## 3. Reliability of repeated outer folds

The 3×5 outer folds provide useful paired stability, but they are overlapping resamples of the same patients, not 15 independent replications. K03 repeat means are:

- 2027: **0.656512461210**;
- 2028: **0.650908663028**;
- 2029: **0.642361463488**.

The repeat used most often for first-stage screening is K03's highest. K03 fold SD is 0.021004 and range 0.623231–0.679827. Candidate deltas are properly paired, but rankings can still change across repeats, particularly when thresholds are 0.001–0.003.

Terminal first-repeat screening in M12B, M13, M14B, M15, M16.1, and M16.2 means many of those branches should be classified **inconclusive**, not adequately unsuccessful, unless effects are materially negative. Full-panel 15-fold campaigns such as M8A Stage C, M8C, M9, M18, and M19 provide stronger within-development evidence.

## 4. Adaptive selection bias

Nested CV prevents fold-local leakage but cannot remove selection across milestones. The same 974 outcomes supported feature discovery, family selection, ensemble construction, normalization choices, thresholds, and subsequent research strategy. Later positive results are adaptive estimates, not independent validation.

Useful calibrations:

- M12B duplication-control 3x gained **+0.000752** over K03 on repeat 2027 with 3/5 nonnegative folds.
- M19 B03 exceeded its permuted control by only **+0.000092**, CI [−0.001197,+0.001329].
- M9.1 W10 had development +0.001711 with a positive bootstrap CI, then confirmation delta **−0.001579**.

These do not prove every small effect is null. They show why sub-0.001 effects and “nonnegative folds” are not secure evidence, and why negative screening should not be treated as proof of absence either.

## 5. Confirmation evidence and its limits

The independent 172-patient confirmation campaign is the strongest local comparison:

| Model | Development repeated CV | Confirmation C |
|---|---:|---:|
| K03 | 0.649927529242 | **0.605684210526** |
| M9.1 W10 | 0.651638516494 | **0.604105263158** |

K03's development-to-confirmation drop is **0.044243318716**. Challenger-minus-K03 is **−0.001578947368**, bootstrap 95% CI **[−0.006700755447,+0.003263469299]**. They disagree on only 157/9,500 comparable pairs (Spearman 0.99837). The result is appropriately inconclusive: it neither supports the challenger nor precisely estimates deployment performance.

K04 later absorbed those 172 patients into full-data training. No independent local registry holdout remains. New random splits of the repeatedly analyzed development set would be exploratory only and must not be called confirmation.

## 6. Bootstrap interpretation

The patient-level stratified bootstrap correctly uses common patient multisets across candidates/repeats and fixed OOF predictions. It measures conditional patient-resampling variability of a fixed pipeline's OOF predictions. It does not include:

- model refitting or inner selection;
- feature/representation/campaign selection;
- repeated-fold independence;
- model misspecification;
- acquisition shift or trial transportability.

`P(Δ>0)` is a bootstrap frequency, not a posterior superiority probability. Percentile intervals can be useful diagnostics while still being optimistic after adaptive selection. M9.1's development/confirmation contrast is a concrete warning.

## 7. Practical thresholds and first-repeat gates

M4's 0.021259 margin was sensibly made nonmandatory. Later +0.001/+0.003 clean and +0.005 worst-stress routes are engineering continuation rules, not statistical significance tests or clinical minimally important differences.

A defensible approach is to distinguish:

- **deployment threshold:** larger, stable, robust, independently credible improvement;
- **research continuation threshold:** small but mechanistically coherent and matched-control signal worth diagnosis;
- **negative closure:** materially negative or repeatedly null effect under a materially adequate test.

Current protocols sometimes use the same route to reject both deployment and the entire research family. That can prematurely discard promising methods. Conversely, lowering thresholds to chase many tiny effects would increase adaptive overfitting. The remedy is fewer predeclared material hypotheses with matched controls, not indiscriminate threshold relaxation.

## 8. Robustness scenarios: useful but limited

- **S01/S04:** often no-ops when QRS/PR and unsupported fields were never included.
- **S02:** one deterministic thinning seed at 75%/50%; not a site acquisition model.
- **S03:** encoded-input ablation; not retraining under a new acquisition process.
- **S05:** complete modality dropout; extreme and uses a clean-fitted model, not adaptation.
- **Schedule stresses:** remove/select existing observations; cannot create a different patient–visit relationship.
- **M8C.3 timing:** perturbs outcome times for sensitivity scoring, not predictors or training.
- **M12C feature-block stresses:** several are no-ops for compact/transfer models, so “19 scenarios” overstates independent coverage.

The scenarios are valuable for testing implementation stability and sensitivity to constructed mechanisms. They cannot estimate trial C or prove domain generalization.

## 9. Pseudo-domains and subgroup analyses

Pseudo-domains are overlapping registry subsets defined by age, ECOG, stage, grade, treatment, or record availability. They are not independent trial populations. M18B shows appropriate fail-closed behavior: only 8/10 directions were eligible on all folds; stage below-IV→IV failed ESS in 3/15 folds and NSAI yes→no in 15/15. Small groups such as baseline ECOG 2–4 (70 patients) and chemotherapy yes (14) are fragile or descriptive-only.

Within-domain C and macro averages still do not reveal whether gains come from:

- within-subpopulation pairs;
- cross-subpopulation pairs;
- changed case-mix weights;
- censoring composition.

M19R addresses this gap by decomposing existing comparable pairs. For K03, within-stage-IV concordance is 0.59939 versus below-IV 0.66587 and cross-stage 0.65079; short-gap concordance is 0.55920 versus >730-day 0.70730. These are more actionable than another pseudo-domain average.

## 10. Registry-wide versus within/cross-subpopulation discrimination

The official registry C includes all admissible pairs within the registry test stratum. It rewards both:

1. separating patients across baseline clinical groups; and
2. ordering patients within each group.

A model can improve the first while doing little for the second. Case-mix differences between development, confirmation, public, private, registry, and trial populations can change C even when patient-specific hazards are unchanged. Censoring adds another composition effect because it determines later-survivor availability.

Therefore future reports should distinguish:

- registry-wide discrimination (official local metric);
- within-subgroup pair concordance;
- cross-subgroup pair concordance;
- case-mix-standardized concordance (exploratory);
- event/event versus event/censor pairs;
- time-gap/censoring strata;
- acquisition sensitivity;
- true cross-domain generalization (not locally observable for trial).

These quantities answer different questions and should not be collapsed into a “robustness” label.

## 11. Additional validation designs without reopening confirmation

All remain exploratory development designs:

- **Comparable-pair decomposition:** event/censor, time-gap, within/cross clinical group, and patient influence.
- **Case-mix-standardized C:** fixed clinical-group weights with explicit estimand and bootstrap limitations.
- **Leave-clinical-subpopulation-out:** tests transport across constructed registry groups, not independent confirmation.
- **Censoring-weighted sensitivity:** IPCW or alternative pair weights with clear assumptions and support diagnostics.
- **Schedule/censoring simulation:** only if mechanistically justified and presented as simulation, never measured trial performance.
- **Research-selection sensitivity:** report all predeclared candidates, first-repeat versus full-repeat rank reversals, and negative controls rather than only shortlisted winners.
- **Small locked confirmation alternative:** unavailable now; no consumed confirmation reuse and no new independent registry population exists locally.

The M19R pair audit is an example of a new diagnostic that requires no model refitting and no additional patient access.

## 12. M18 historical opportunity matrix caution

`src/novartis_pfs/m18/strategic.py:99` assigns M7 `delta_vs_REF_K02_AFT_ECOG_CLEAN` to `clean_delta_vs_k03`. This mislabels delta-vs-K02 as delta-vs-K03:

- matrix K02 +0.014299861909 is actually K02−K01; correct K02−K03 is **−0.007061499988**;
- matrix M7_AFT_ECOG_MOD +0.000412055702 is candidate−K02; actual candidate−K03 is **−0.006649444286**.

The matrix also mixes 15-fold and repeat-2027 reference designs and omits M4–M6, M8A, M9.1, M18, and M19. It is a useful descriptive index but not a complete multiplicity registry or safe ranking source. Historical artifacts remain unchanged; this M19R document is the versioned correction.

## 13. Recommended validation changes

1. Preserve frozen M3 splits, exact metric, fold-local isolation, and consumed-confirmation prohibition.
2. Add M19R pair decomposition to future evaluations as secondary diagnostics, not new selection targets by default.
3. Replace terminal first-repeat family rejection with explicit “inconclusive” unless effects are materially negative or a full locked evaluation is performed.
4. Limit new campaigns to a small number of materially different hypotheses with matched controls and negative controls.
5. Report selection history and avoid treating repeated development bootstrap CIs as confirmatory.
6. Keep practical deployment thresholds separate from research continuation decisions.
7. Do not optimize new model/ensemble choices on existing OOF arrays during this review; any future OOF-only normalization diagnostic must be followed by fixed fold-local verification.
8. Never represent new development splits, pseudo-domains, schedule simulations, or public leaderboard values as independent trial/combined-score evidence.

## 14. Bottom line

The current strategy is aligned with the **registry part** of the competition metric and strong on leakage control. It is not aligned in the sense of measuring the actual equal-weight trial+registry deployment objective, which is locally impossible. The largest validation improvement available is not another split or more repetitions; it is better decomposition of what existing C-index gains mean and more honest classification of inconclusive research families.

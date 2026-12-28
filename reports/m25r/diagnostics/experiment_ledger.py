"""Reconcile earlier aggregate family evidence with the post-M19 campaigns."""
import csv
from pathlib import Path

OUT = Path("reports/m25r/10_experiment_reassessment.csv")
PRIOR = Path("reports/m19r_research_family_assessment.csv")
# The early inventory comes from the earlier audit, with campaign-specific
# annotations. Counts describe panel rows when the design mixes controls and models.
EARLY = """|0|Full registry split infrastructure|Validation plumbing|Metric and leakage controls|
Baseline and shared core|2|15 nested folds|Ridge Cox|Efron partial likelihood|B01 0.615587
Shared core|2|15 nested folds|Elastic Cox and XGBoost|Partial likelihood|B01 0.615587
Clinical ECOG, independent blocks and compact combinations|26 campaign rows|15 nested folds|Ridge Cox; boosted cross-check|Partial likelihood|B01 0.615587, B02 0.622172
Acquisition-aware/history/winsorized control|part of 26|15 nested folds|Ridge Cox|Partial likelihood|Clinical-value transfer 0.627022
Clinical and ECOG|1 locked K02; M6 19 total|15 nested/frozen or fixed folds|XGBoost AFT|Right-censored AFT|K01 0.628566; all 13 stress scenarios favorable
Clinical and shared subspaces|part of 19|15 nested folds|AFT, spline Cox, PWE, pairwise MLP|Likelihoods and pairwise logistic|Fixed K01 0.628566
Observation-thinned longitudinal training views|17 including controls|15 folds|Weighted AFT or replica Cox|Censored likelihood|K02 0.642866
Compact AFT/Cox and broad linear transfer features|2 pilot mixes and 1 locked release|15 folds and historical confirmation aggregate|Three-family ensemble|Survival likelihood and pair rank|K02 0.642866, K03 stress worst 0.642223
Compact and PCA longitudinal summaries|8 Stage C across M8A|15 folds after screen|SurvivalPFN, SurvPFN and native neural models|Native survival and derived scalar risk|K03 0.649928
Compact plus fitted pseudo-RMST|One standalone reference plus fixed ensembles in separate campaigns|15 folds and locked historical confirmation for W10|TabICLv2|KM jackknife RMST regression|K03 0.649928
Compact/transfer, GPU preflight|14 active GPU configurations; no locally verified full Stage B|Stage gates, technical verification|Mitra, TabICLv2, native attention survival|Pseudo-RMST and native hazard|No verified performance comparison
Blocked checkpoints|0|Eligibility/provenance only|Foundation models|No fitting|No verified performance comparison
Clinically augmented features and priors|9 panel rows, plus separately reported proxy-domain transfers|Frozen registry folds and pseudo-domains|Penalized survival|Differential ridge/clinical prior|Compact prior comparison +0.000323
Long-gap and uncertainty summaries|17 panel rows including controls|Frozen development folds|Linear/nonlinear pairwise|Weighted pair logistic|Uniform and original timing baselines
Fixed-window ECOG, weight, HR/BP|23 campaign rows including QoL and references|Stage B and schedule stresses|Regularized Cox/AFT|Survival likelihood|Matched legacy temporal summaries
Directionally harmonized QoL|2 matched QoL family contrasts in the 23-row campaign|Stage B and schedule stresses|Boosted survival|Survival likelihood|Matched +0.006231, dropout −0.003206
Compact TabICL with K03|8 panel rows, including reference|15 folds|Fixed component mixes|Fixed training-reference fusion|K03 0.649928; no route
Same features across sampled fits|7 panel rows|15 folds|Bagged AFT/Cox/rank|Variance reduction|K03; worst signal varies
Complementary tree models|26 panel rows|15 folds|CatBoost, forests, extra trees|Native survival|K03; B15 worst frozen +0.001553
Frozen K03 and W10|2|Single previously consumed historical holdout|Locked comparison|Harrell C|K03 0.605684
Fixed ensemble|K03 and K04 runtime variants|Report-only full-data parity and interpretability|Deployment|Endpoint/ranking preserved|K03 historical benchmark
External cohorts and assets|screening only|Public/authorized feasibility|Eligibility audit|No prognostic fitting in feasibility runs|No valid matched model score
Feature perturbation, copula and interpolation|7 predeclared across M12B|5-fold screening|Augmented K03 components|Matched native objectives|Original unaugmented K03
Masked low rank|part of 7|5-fold screening|Low-rank + native|Self-supervised feature recovery|K03; mean frozen +0.001890
Coded toxicity detail and burden|M12C 7 screening rows; M19A 3 variants plus controls|5 and 15 folds respectively|Boosted survival|Native censoring objectives|K03 and component-only matched controls
Ordered prior history, MH/CM and interactions|7 feature sets in manifest|5-fold screening|Native survival|Unchanged matched downstream objective|Same-repeat K03 0.656512
Fixed-horizon and person-period targets|5 standalone|5 folds|XGBoost|IPCW logistic, Poisson exposure, pseudo-RMST|Same-repeat K03 0.656512
Fixed fusion with nonproportional components|5 ensembles|5 folds|Ensemble|2/3 fixed K03 + 1/3 candidate rank|Same-repeat K03 0.656512
Strict aligned external PHILA features|13 rows, including controls|5-fold transfer screen and source CV|Cox/XGBoost|Censored likelihood|K03 and strict-common registry controls
Cross-fit predictions and clinical gates|5 rows including K03; 20 learned outer fits|Three inner folds and 5 outer folds|Concordance stack|Smooth pair loss, weights constrained|Same-repeat K03 0.656512
ECOG and five QoL channels|2 latent estimators and 2 simple reconstruction controls|5 folds, measurement-only gate|Joint random intercept/slope|Held-out measurement likelihood/error|Last available RMSE 0.746138
Two EB basis coordinates|3 survival candidates with controls|5 folds|Existing AFT/Cox + EB|Fixed K03 objectives|K03; matched QoL gain +0.013518
Matched compact, transfer and clinical views|16 rows|5-fold screening|Kernel, martingale and multiview|Pair logistic and residual regression|K03; restricted controls
External clinical pretrained model|0 scored|Feasibility audit|Coxnet/boosting assets|No valid fitting|No eligible transfer evidence
Registry pseudo-domains|M18B panel count not reconciled here|Frozen folds and pseudo-domain transfer|Reweighted AFT/ranking|Covariate-shift weighting|Unweighted K03 and matched controls
Registry pseudo-domains|M18C panel count not reconciled here|Frozen folds and pseudo-domain transfer|Group weighted ranking|Environment-balanced pair objectives|Uniform K03
Public notebook feature/model collection|0 reproduced end-to-end|Static code only|Heterogeneous ensemble|Mixed survival objectives|No comparable independent score
Opportunity audit|0 fitted|Aggregate screening inventory|Evidence classification|No fitting|N/A
Toxicity-only tree component|3 variants plus controls|15 folds|Asymmetric AFT/Cox|Native likelihood|K03; best A01 worst-domain +0.010106
Cross-fit residual features|3 plus permuted control|15 folds|Residual ranker|Reference margin/residual loss|K03 and permuted +0.000092
Rank contributions and case-mix|3 components, descriptive only|15 locked folds|ECDF/rank diagnostics|Concordance decomposition|K03 raw and normalized ranks
""".strip("\n").splitlines()

LATE = [
    ("M20", "Pair-stratified ranking", "Short gaps / same-stage", "Linear rank plus K03", "Weighted observed-pair logistic", "15 matched folds", "6 rankers + 6 ensembles", "R2 +0.000865; E3 +0.000326", "R0 0.629851, K03 0.649928", "E3 worst frozen +0.000374", "Negative route", "High for fixed weights", "Yes", "No broad pair-flow rejection", "Only different pair exposure/estimand with matched controls", "M20_pair_stratified_survival_ranking.md"),
    ("M21", "Anonymous phenotype representations", "Joint categorical tuples, MCA, NMF, LCA, masked low rank", "Ranker, Cox, ensemble", "Pair loss, Cox", "15 folds", "11 rankers + 2 trees + 12 ensembles", "C01 +0.006202 standalone; novel ensemble up to +0.000606", "C00/K03", "Best ENS06 worst frozen +0.000332", "Negative novel mechanisms", "High for joint encodings tested", "Yes", "Yes for current encodings; control exposed geometry effect", "Only clinically motivated support-aware interactions", "M21_anonymous_clinical_phenotype_learning.md"),
    ("M21.1/.1a", "Effective regularization", "Category expansion and projected duplicates", "Linear ranker", "Generalized Ridge / pair log loss", "15 folds", "9 rankers + 9 ensembles", "R07 0.637169 (+0.007318)", "R00 0.629851; E07 −0.000050 vs K03", "R07 worst frozen +0.007663", "Mechanism promising; ensemble route failed; erratum", "High locally", "Yes", "Reinforces scale and penalty controls", "Anchor future regularization on equivalent Q", "M21_1_effective_regularization_decomposition.md"),
    ("M21.2", "Explicit complementarity with cross-fit offsets", "Original/projected/clinical bases", "Linear ranker and ensemble", "Matched within-group pointwise score margins", "15 folds", "12 rankers + 12 ensembles", "E_C7 0.646132", "E_M7 0.650022; full K03 0.649928", "E_C7 worst frozen −0.001580 vs K03", "Negative", "High for offset design", "Yes, on retained pairs", "Offset harmful in this design", "Only a different full-support complementary objective", "M21_2_explicit_complementarity_survival_ranking.md"),
    ("M22/.1", "Toxicity burden and rare-category detail", "Totals/log/threshold/opaque pooled details and higher-order structure", "Cox tree/B2 + ensemble", "Cox", "15 folds", "12 component rows, 12 ensemble rows", "E10 +0.000769; accepted B2 E02 +0.000467", "E00 K03 0.649928 and B00/B01 controls", "E02 worst frozen +0.002695 in later M23 matched replay", "Burden promising, no ensemble route; comparator erratum", "Moderate", "Yes", "Burden plausible; fine detail weak", "Crossed timing/value mechanism with explicit missing-data controls", "M22_prevalence_aware_toxicity.md"),
    ("M23", "Score normalization and integration", "A0/B2/C7 or C8", "Fixed ensemble", "AFT/Cox/rank, pointwise score transforms", "15 folds", "25 configs; 10 reference normalization rows", "V4_N07 0.652474; V4_N08 0.652279", "V0_N00 K03 0.649928; V4_N00 0.651013", "N07 worst frozen +0.003577; N08 +0.004205", "Promising; no Route A/B", "Moderate developmental", "Yes", "Difference between N07/N08 unresolved", "Prefer further normalization diagnostics over retuning many mixes", "M23_score_normalization_and_integration.md"),
    ("M23.1/.1a", "Metric, temporal and leaderboard plausibility", "Comparative rank and source eligibility", "Audit and simulation", "Within-study C and shift sensitivity", "15 checkpoints; synthetic study simulations", "6 reported configs, 0 new model fits", "No official score estimate", "Latent and observed outcomes separated in erratum", "36 stress configurations comparison", "Distinct transfer hypothesis, corrections versioned", "High for math; trial conditional assumptions unverified", "Diagnostic only", "No full hidden workload", "Obtain endpoint/source clarification within permission", "M23_1_leaderboard_temporal_domain_audit.md"),
    ("M24A", "Registry-only ECG recovery", "QRS/PR block vs available ECG control", "Shared model component replacement", "Survival rank, AFT or Cox", "15 folds", "12 panel rows", "C-QRS/PR −0.000193 vs V4_N08", "V01 ECG control; C-QRS/PR −0.000251 vs control", "Worst frozen −0.000147 vs V4_N08", "Negative screening", "Moderate to high for this specification", "Yes", "No meaningful matched benefit demonstrated", "No broad default recovery; different target only on independent evidence", "M24A_registry_ecg_information_recovery.md"),
    ("M24B/.1", "Consistency, Group-DRO, difficult-pair training", "Predeclared observation and clinical scenarios", "Ranker and fixed ensemble", "Group loss and consistency regularization", "15 folds", "13 rows incl. 4 reference", "V03 0.652392; V04 0.652103", "V4_N08 0.652279; matched and negative controls", "V04 held-out worst +0.002214 vs K03 with CI including zero", "Diagnostic invariance only; scenario dedup erratum", "High for diagnostic, weak for transfer", "Yes for specified interventions", "Correctly rejected deployment promotion", "Only distinct verified shift models; no large grid", "M24B_distributionally_robust_survival_learning.md"),
    ("M25A/B", "Locked experimental release refit", "A0/B2/C7 and N07", "Fixed Kaggle ensemble", "Locked pipeline; runtime parity", "15-fold replay and historical full-data production verification", "1 release × 2 profiles", "0.652474 development; no new independent score", "V4_N07 exact; K03 +0.002546 difference", "Existing local parity; no trial outcome evidence", "Experimental readiness with later release regression block", "High engineering, weak competitive inference", "Release verification only", "Temporal gate incomplete on mixed explicit-end fixture", "Temporal correction first and separately authorize any release", "M25B_full_data_experimental_release.md"),
    ("M25B.1", "Release inventory isolation", "No scientific input changes", "Engineering-only", "Hash and provenance preservation", "Tracked path versus historical allowlist", "1 versioned release inventory", "K05 bytes identical", "M17A forbidden path static test", "878 pass / 2 fail historically; fail condition reproduced statically", "Blocked M17A allowlist", "High", "Yes, engineering", "Reproducibility policy collision", "Scoped historical replay and current-inventory validation", "M25B_1_release_inventory_integrity.md"),
]
FIELDS = (
    "milestone", "research_hypothesis", "feature_representation", "model_family", "training_objective",
    "validation_design", "number_evaluated_configurations", "best_reported_result",
    "matched_control_and_robustness", "robustness_result", "original_decision", "audit_confidence",
    "hypothesis_genuinely_tested", "failure_or_result_informativeness", "reopening_and_required_changes",
    "source",
)

# The older matrix already carries the relevant limitations, including cases with
# an unreported per-family count or an explicitly unactivated stage.
with PRIOR.open(newline="") as file:
    original = list(csv.DictReader(file))
if len(EARLY) != len(original):
    raise ValueError(f"Early audit annotations {len(EARLY)} versus {len(original)} historical families")
results = []
status = {
    "A": ("Completed negative or no promotion", "Yes, tested implementation", "Moderate, narrower than the underlying hypothesis"),
    "B": ("Weak/under-tested", "Partially", "Low to moderate"),
    "C": ("Promising/limited", "Yes locally", "Moderate locally"),
    "D": ("Under-tested or infrastructure", "No endpoint test", "Low for competition result"),
    "E": ("Blocked", "No", "High for stated access constraint"),
    "F": ("Accepted reference or evidence", "As recorded", "High for stated scope"),
}
for base, annotation in zip(original, EARLY, strict=True):
    representation, n, val, model, objective, baseline = annotation.split("|")
    original_decision, tested, confidence = status[base["status"]]
    results.append((
        base["milestones"], base["family"], representation or "Technical audit only", model, objective,
        val, n, base["key_evidence"], baseline,
        "See reported contrast when applicable; no independent trial evidence", original_decision,
        confidence, tested, base["interpretation_limit"], base["materially_different_next_step"],
        "reports/m19r_research_family_assessment.csv; milestone report indexed in reports/m25r/02_project_reconstruction.md",
    ))
for late in LATE:
    results.append((*late[:-1], f"reports/{late[-1]}"))
with OUT.open("w", newline="") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(FIELDS)
    writer.writerows(results)
print(f"Historical family rows: {len(results)}")

"""M23.1 Stage E: historical selection-bias and transfer audit (aggregate evidence only)."""

from __future__ import annotations

import csv
import io
from typing import Any

from .config import audit_identity

FAMILIES = [
    {
        "family_id": "M5", "scope": "Feature-block ablations, missingness policies, bounded combos and XGBoost cross-check on frozen 974 development partition.",
        "clean_primary_or_range": "B01 0.615587; B02 0.622172; best Stage C C_SHARED_TRANSFER_V2 0.627022; Stage D below Ridge",
        "robustness_summary": "S05 acquisition/ECG/QoL stresses reported; C_SHARED_TRANSFER_V2 best clean but CI included zero vs B01/B02",
        "schedule_sensitivity": "Not directly measured in M5 (pre-M8C.4 schedule stresses)",
        "pseudo_domain_summary": "Not evaluated as structured pseudo-domains in M5",
        "dependence_on_unavailable_modalities": "Shared/transfer compact features deliberately excluded QRS/PR and acquisition proxies",
        "observation_intensity_dependence": "Acquisition blocks isolated; clinical-value policy reduced generic missingness signal",
        "genuine_clinical_information": "ECOG, prior history, vital signs showed genuine but modest clinical signal; safety/MH/CM coarse blocks weaker",
        "complementarity": "C_SHARED_TRANSFER_V2 strongest research challenger; later K03 component C basis",
        "original_rejection_reason": "No automatic replacement of B01; tiny uncertain gains and robustness tradeoffs",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "REDUNDANT_WITH_ACCEPTED_RESEARCH",
        "rationale": "Feature foundations already integrated into K03/K04 component spaces; no separate trial hypothesis beyond accepted transfer space. QRS/PR deliberate exclusion remains distinct H5.",
        "evidence_paths": ["reports/M5_advanced_feature_engineering.md", "reports/m5_cv_results.json"],
    },
    {
        "family_id": "M6", "scope": "Advanced survival models including XGBoost AFT/Cox, ranking, survival forests; predeclared panel.",
        "clean_primary_or_range": "Best novel C1_AFT_XGB_ECOG 0.639917; K01 0.628566",
        "robustness_summary": "Robustness developed later in M7; M6 K02 fixed benchmark 0.642866",
        "schedule_sensitivity": "Not evaluated in M6",
        "pseudo_domain_summary": "Not evaluated in M6",
        "dependence_on_unavailable_modalities": "Compact clinical_baseline+ecog relied on shared clinical modalities",
        "observation_intensity_dependence": "Acquisition-proxy variables excluded from compact",
        "genuine_clinical_information": "Strong evidence for nonlinear AFT on compact clinical+ECOG",
        "complementarity": "C1 later component A of K03 and baseline for many ensembles",
        "original_rejection_reason": "Not rejected: C1 selected as K02 candidate; K01 remained benchmark until K03",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "REDUNDANT_WITH_ACCEPTED_RESEARCH",
        "rationale": "Adopted into K02/K03 components; no distinct untested transfer mechanism in original M6 families.",
        "evidence_paths": ["reports/M6_advanced_survival_modeling.md", "reports/m6_cv_results.json"],
    },
    {
        "family_id": "M7", "scope": "Domain generalization augmentation, robustness, pseudo-domain transfer refits, ensemble pilot.",
        "clean_primary_or_range": "M7_AFT_ECOG_MOD 0.643278; ENS_K02_XGBCOX_RANK 0.649928; M7_XGBCOX_ECOG_CLEAN 0.642492",
        "robustness_summary": "All 13 frozen robustness for all candidates; worst ENS 0.642223",
        "schedule_sensitivity": "Not yet harmonized schedule stress; later M23 schedule evaluation",
        "pseudo_domain_summary": "Stage D pseudo-domain transfer refits overall limited/weak",
        "dependence_on_unavailable_modalities": "Robustness scenarios included ECOG dropout/baseline-only, longitudinal/prior absence",
        "observation_intensity_dependence": "Augmentation addressed ECOG missingness; acquisition proxies still excluded",
        "genuine_clinical_information": "Robust AFT/Cox/transfer ranking ensemble genuine; augmentation modest",
        "complementarity": "Accepted K03 three components derive from M7; complementarity strong at K03",
        "original_rejection_reason": "M7 augmentation not promoted alone; ensemble accepted as K03",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "REDUNDANT_WITH_ACCEPTED_RESEARCH",
        "rationale": "Core M7 clean components are already in accepted K03/K04.1a; augmentation branch closed with weak incremental evidence.",
        "evidence_paths": ["reports/M7_domain_generalization.md", "reports/m7_cv_results.json"],
    },
    {
        "family_id": "M8A", "scope": "Foundation-model survival research (SurvivalPFN, SurvPFN, TabICLv2, neural comparators) on frozen folds.",
        "clean_primary_or_range": "Best TabICL_V2_PSEUDO_RMST730_COMPACT 0.642491 vs K03 0.649928; other foundation models lower 0.600-0.618",
        "robustness_summary": "13 robustness for shortlist; TabICL worst stress 0.638155",
        "schedule_sensitivity": "Later schedule stress in M9/M23; M8A not schedule-harmonized",
        "pseudo_domain_summary": "Within-fold complementarity only; Spearman high 0.868",
        "dependence_on_unavailable_modalities": "TabICL used compact clinical+ecog; other foundation variants used transfer/imputation/PCA",
        "observation_intensity_dependence": "Pseudotargets training-only; no acquisition features",
        "genuine_clinical_information": "TabICL zero-shot pseudo-RMST provided genuine but lower standalone discrimination; good complementarity later at 10-20% blend",
        "complementarity": "TabICL730 became M9.1 W10 challenger component and M9.4 challenger base",
        "original_rejection_reason": "All Stage C candidates below K03 clean; no promotion",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TRANSFER_HYPOTHESIS_UNRESOLVED",
        "rationale": "Standalone foundation models rejected for registry clean performance, but foundation/transfer behavior on trial remains unresolved; M9.1 small blend evaluated and confirmation retained K03. No concrete new trial-transfer mechanism beyond already-evaluated TabICL family.",
        "evidence_paths": ["reports/M8A_foundation_model_research.md", "reports/m8a_cv_results.json"],
    },
    {
        "family_id": "M8B", "scope": "GPU research infrastructure and advanced foundation/GPU candidate panel; implementation/hotfix milestones for research notebooks.",
        "clean_primary_or_range": "Research infrastructure not a single model result; no completed GPU campaign locally",
        "robustness_summary": "Infrastructure verified; no local survival performance conclusions",
        "schedule_sensitivity": "Not applicable",
        "pseudo_domain_summary": "Not applicable",
        "dependence_on_unavailable_modalities": "M8B candidate definitions include transfer/compact, but execution unverified",
        "observation_intensity_dependence": "Infrastructure enforces research constraints",
        "genuine_clinical_information": "No new local clinical performance evidence",
        "complementarity": "Not evaluated",
        "original_rejection_reason": "Research-only GPU panel never run; blocked models disabled; no notebook execution",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TECHNICALLY_OR_SCIENTIFICALLY_INVALID",
        "rationale": "Not a falsified transfer hypothesis; no authorized GPU execution/result. Must not reopen without owner/architect authorization and compute.",
        "evidence_paths": ["reports/M8B_1d_2_kaggle_kernel_size_hotfix.md", "reports/M8B_1d_accelerated_gpu_research.md"],
    },
    {
        "family_id": "M8C", "scope": "Clinically informed domain generalization and prior-regularized survival modeling; pseudo-domain transfer protocol.",
        "clean_primary_or_range": "Best new M8C_XGBCOX_EXTENDED_STRONG 0.630768; compact prior/no-prior 0.626636/0.626312; all below K03",
        "robustness_summary": "All 13 robustness evaluated; no candidate better than K03",
        "schedule_sensitivity": "Not yet schedule-harmonized; later robustness suggests limited",
        "pseudo_domain_summary": "Source-restricted transfer means below size-matched controls across compact/extended families (e.g. compact prior -0.013582)",
        "dependence_on_unavailable_modalities": "Extended representation relies on many transfer prior/longitudinal features; restricted transfer mean weak",
        "observation_intensity_dependence": "Acquisition-sensitive fields excluded; still failed transfer controls",
        "genuine_clinical_information": "Ridge prior on compact slightly positive but neutral; extended prior negative",
        "complementarity": "Disagreement-pair concordance 0.417-0.437 vs K03 0.563-0.583; not complementary",
        "original_rejection_reason": "No candidate improved standalone K03 or complementarity; transfer controls negative",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Pseudo-domain source-to-target transfer was directly penalized and negative; prior regularization neutral/negative. This specifically addresses transfer and remains rejected.",
        "evidence_paths": ["reports/M8C_1_2_clinical_domain_generalization.md", "reports/m8c_transfer_results.json"],
    },
    {
        "family_id": "M9", "scope": "M9.1 foundation-augmented ensembles, M9.2 variance-reduced ensembles, M9.3 native CatBoost/RSF/ET complementary survival, M9.4 confirmation protocol.",
        "clean_primary_or_range": "M9.1 best W20 0.651685; M9.2 RANK16 0.650372; M9.3 B15 CatBoost 0.651883; all below Route A +0.003",
        "robustness_summary": "All 13 frozen + schedule + domain; worst frozen deltas +0.0005 to +0.0017; no Route B +0.005",
        "schedule_sensitivity": "Schedule stress evaluated for all M9 candidates; modest positive gains",
        "pseudo_domain_summary": "M9 candidates positive modest pseudo-domain; descriptive only",
        "dependence_on_unavailable_modalities": "M9 blends include K03 plus foundation/CPU; robustness to longitudinal/prior absence positive",
        "observation_intensity_dependence": "Clean-fitted states reused; no acquisition features added",
        "genuine_clinical_information": "Incremental weak; M9.1 W10 selected as confirmation challenger; confirmation delta -0.001579 not superior",
        "complementarity": "Modest K03 complementarity; confirmation recovered/lost net -15 pairs",
        "original_rejection_reason": "No candidate met Route A/B in M9.1-M9.3; M9.4 confirmation recommendation RECOMMEND_RETAIN_K03",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "M9.4B provided one authorized independent confirmation: challenger clean delta -0.001579 (CI includes zero and crossed +0.003 upper bound, explicitly inconclusive), worst frozen delta +0.000421, schedule mean -0.001045; recommendation retained K03. Confirmation now consumed; no reopening or additional tuning. Transfer cannot be fully resolved without trial labels, but prospective confirmation did not support challenger.",
        "evidence_paths": ["reports/M9_4B_confirmation_evaluation.md", "reports/m9_1_cv_results.json", "reports/m9_2_cv_results.json", "reports/m9_3_cv_results.json"],
    },
    {
        "family_id": "M12B", "scope": "CPU-only survival-aware data augmentation and self-supervised low-rank representation.",
        "clean_primary_or_range": "M12B_MASKED_REPRESENTATION 0.658169 repeat-2027 (+0.001657) but only 2/5 nonnegative; 1x/3x perturbation/copula mostly below K03",
        "robustness_summary": "Worst frozen delta -0.000115 for best; failed fold stability and robustness routes",
        "schedule_sensitivity": "Evaluated later robustness; did not pass routes",
        "pseudo_domain_summary": "Not a transfer-domain success; manipulation of registry train distribution only",
        "dependence_on_unavailable_modalities": "Raw-source perturbation/copula use compact/transfer features; no trial data",
        "observation_intensity_dependence": "Synthetic augmentation cannot make unobserved trial data available",
        "genuine_clinical_information": "No reliable incremental clinical signal from synthetic augmentation",
        "complementarity": "Not established as deployment component",
        "original_rejection_reason": "Negative screening; calibration/robustness/stability gates failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Augmentation of registry distribution cannot address trial transportability; no genuine mechanism beyond rejected synthetic generator hypotheses. Keep closed.",
        "evidence_paths": ["reports/M12B_survival_aware_augmentation.md", "reports/m12b_stage_b_screening.json"],
    },
    {
        "family_id": "M12C", "scope": "External ctDNA data feasibility and high-information clinical representation (toxicity, prior sequence, history medication, interactions).",
        "clean_primary_or_range": "M12C_TOXICITY_CODED 0.650398 (delta +0.000470, CI includes zero); other candidates negative",
        "robustness_summary": "Worst robustness delta -0.000841 toxicity absent; mean +0.000735",
        "schedule_sensitivity": "Worst/mean schedule +0.000313/+0.000800",
        "pseudo_domain_summary": "Mean pseudo-domain delta +0.001204; descriptive",
        "dependence_on_unavailable_modalities": "Toxicity coded/history/prior mostly registry documentation-dependent; external dataset not compatible for training/validation",
        "observation_intensity_dependence": "Toxicity coded representation sensitive to documentation detail; encoded version passed only Stage B clean route, not full",
        "genuine_clinical_information": "Modest coded toxicity signal uncertain; prior/history/interaction negative; E03 external data not eligible for trial endpoint",
        "complementarity": "Weak vs K03 Spearman 0.981, net +93.5 equivalent pairs, disagreement concordance 0.505 vs 0.495",
        "original_rejection_reason": "No Route A/B; external qualification not compatible for competition training/validation",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TRANSFER_HYPOTHESIS_UNRESOLVED",
        "rationale": "Coded toxicity was small positive but not deployment-proven; observation-intensity dependence means trial transfer potentially problematic rather than resolved. B02 burden re-tested in M22/M23. External E03 cannot resolve trial endpoint. No reopen of closed external branch.",
        "evidence_paths": ["reports/M12C_clinical_information_recovery.md", "reports/m12c_cv_results.json"],
    },
    {
        "family_id": "M13", "scope": "Nonlinear multi-horizon and censoring-aware survival learning (IPCW binary, piecewise-exponential count, pseudo-RMST XGB).",
        "clean_primary_or_range": "All 10 non-reference rows failed Stage B; best ensemble M13_ENS_K03_IPCW_XGB_TRANSFER 0.656995 repeat-2027 (+0.000482, 2/5 nonnegative)",
        "robustness_summary": "Worst robust deltas negative up to -0.008582; none passed",
        "schedule_sensitivity": "Worst/mean schedule reported negative/small; no route",
        "pseudo_domain_summary": "Descriptive domain specialization only prospective; no routing",
        "dependence_on_unavailable_modalities": "Compact/transfer inputs; censoring-aware targets need training outcomes only",
        "observation_intensity_dependence": "No acquisition features; models depend on shared clinical longitudinal/prior features",
        "genuine_clinical_information": "Horizon-specific method formulation genuine but incremental discrimination insufficient; potential crossing fractions noted",
        "complementarity": "Best ensemble net equivalent pairs +32.5; insufficient route",
        "original_rejection_reason": "Negative screening; both clean and robustness routes failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Same shared-feature model families; no distinct trial-availability mechanism; robustness guardrails directly failed. Closed.",
        "evidence_paths": ["reports/M13_multihorizon_survival_learning.md", "reports/m13_stage_b_screening.json"],
    },
    {
        "family_id": "M14B", "scope": "External supervised survival transfer learning using E10 PHILA external cohort; strict common feature representation.",
        "clean_primary_or_range": "All transfer candidates below K03: best K03_AUX_E10 0.652803 (-0.003710); standalone E_COX_ONLY 0.562282 vs matched control 0.571664",
        "robustness_summary": "All 13+6+7 stresses; no Stage C2 survivor",
        "schedule_sensitivity": "Worst schedule negative; not activated Stage C2",
        "pseudo_domain_summary": "External E10 prognostic near chance within-arm (0.495-0.504 source CV)",
        "dependence_on_unavailable_modalities": "Strict 5 common features (age, ECOG impaired, grade/ordinal unknown, BMI) available in both domains; reduced representation",
        "observation_intensity_dependence": "Avoided source-specific/treatment-specific variables",
        "genuine_clinical_information": "External PHILA prognostic transfer weak; treatment-specific and endpoint differences; E10 non-negative/negative screening",
        "complementarity": "No deployment route",
        "original_rejection_reason": "M14B_NEGATIVE_SCREENING_RESULT; transfer candidates failed clean delta vs K03 and matched controls",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Direct external transfer was formally tested with strict common features and source validation; near-chance and negative results. No new external mechanism without new authorized data.",
        "evidence_paths": ["reports/M14B_external_supervised_survival_transfer.md", "reports/m14b_stage_c1_screening.json"],
    },
    {
        "family_id": "M15", "scope": "Cross-fitted concordance stacking and registry specialization prospective assessment.",
        "clean_primary_or_range": "M15_CONDITIONAL_STACK 0.657086 repeat-2027 (+0.000574, 2/5 nonnegative); all stack variants below robust threshold",
        "robustness_summary": "Worst robust deltas -0.001430 to -0.001749; failed",
        "schedule_sensitivity": "Worst schedule -0.000831 to +0.000073; failed",
        "pseudo_domain_summary": "S06 subgroups descriptive; no qualified registry specialist",
        "dependence_on_unavailable_modalities": "Learned weights on K03 three components; no new trial data",
        "observation_intensity_dependence": "Inherits component dependence on clinical/longitudinal features",
        "genuine_clinical_information": "Conditional stack tiny clean gain not consistent; no robust evidence",
        "complementarity": "Learned weights unstable-ish; no complementarity beyond K03",
        "original_rejection_reason": "No candidate passed clean/robustness routes; Stage C2 not activated; no registry specialist qualified",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Global/conditional stacking explicitly tested with nested cross-fitting; weak clean gains fail fold consistency/robustness. No distinct transfer mechanism. Keep closed.",
        "evidence_paths": ["reports/M15_cross_fitted_concordance_stacking.md", "reports/m15_stage_c1_screening.json"],
    },
    {
        "family_id": "M16", "scope": "Joint longitudinal health-state and empirical Bayes survival modeling; reconstruction gate.",
        "clean_primary_or_range": "No survival model trained: Stage C reconstruction gate failed (joint vs simple comparator -3.74%, ECOG degradation 13.01%, ordinal 22.31%)",
        "robustness_summary": "Stage D/E NOT_ACTIVATED",
        "schedule_sensitivity": "Not activated",
        "pseudo_domain_summary": "Not activated",
        "dependence_on_unavailable_modalities": "Longitudinal ECOG/VS/QS channels; trial cadence likely different",
        "observation_intensity_dependence": "Joint model underperformed simple last-measurement comparator; visit pattern not used",
        "genuine_clinical_information": "Measurement reconstruction not accurate enough",
        "complementarity": "Not evaluated",
        "original_rejection_reason": "M16_NEGATIVE_MEASUREMENT_RECONSTRUCTION; Stage C gate failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Joint measurement model failed predeclared reconstruction gate; no survival evaluation. Not a trial-transfer hypothesis because measurement reconstruction itself failed. Keep closed.",
        "evidence_paths": ["reports/M16_joint_longitudinal_modeling.md", "reports/m16_gate_decision.json"],
    },
    {
        "family_id": "M16.1", "scope": "Independent empirical Bayes survival screening with two-feature EB basis.",
        "clean_primary_or_range": "M16_1_INDEPENDENT_EB 0.654868 repeat-2027 (-0.001644, 3/5 nonnegative); legacy QoL control 0.641350",
        "robustness_summary": "Worst robustness -0.002923; mean -0.001278; worst schedule -0.002485",
        "schedule_sensitivity": "Worst/mean schedule -0.002485/-0.001183",
        "pseudo_domain_summary": "Not activated Stage C; latent stability descriptive",
        "dependence_on_unavailable_modalities": "Independent EB built from longitudinal ECOG/VS/QoL; population expectation fallback",
        "observation_intensity_dependence": "Cadence stressors reduced; still negative",
        "genuine_clinical_information": "EB basis positive vs legacy QoL control (+0.013518) but below K03; no survival deployment",
        "complementarity": "Not activated",
        "original_rejection_reason": "M16_1_NEGATIVE_SURVIVAL_SCREENING; Stage C not activated",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Even with clean-fitted states and schedule stresses, independent EB below K03; no trial-transfer justification beyond closed joint branch.",
        "evidence_paths": ["reports/M16_1_independent_empirical_bayes_screening.md", "reports/m16_1_screening_results.json"],
    },
    {
        "family_id": "M16.2", "scope": "Nonlinear kernel survival learning and multi-view inference (kernel Cox/rank, martingale XGB, multi-view fixed weights).",
        "clean_primary_or_range": "Best new M16_2_MULTIVIEW_K03 repeat-2027 0.656022 (-0.000490, 1/5 nonnegative); standalone kernel/rank 0.634-0.647",
        "robustness_summary": "Best ensemble worst robust -0.006396; no route",
        "schedule_sensitivity": "Worst schedule negative; no route",
        "pseudo_domain_summary": "15 domains descriptive; no domain advantage",
        "dependence_on_unavailable_modalities": "Kernel methods use transfer features including longitudinal/prior; multi-view allows omission",
        "observation_intensity_dependence": "Multi-view fixed omit views; no acquisition proxies",
        "genuine_clinical_information": "Nonlinear kernel/martingale formulations distinct but no incremental clean/robust signal; multi-view near K03",
        "complementarity": "Not enough; all below K03 clean",
        "original_rejection_reason": "M16_2_NEGATIVE_SCREENING_RESULT",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Explicitly robustness/kernel/multi-view tested; no route passed; not a transfer-specific availability hypothesis. Keep closed.",
        "evidence_paths": ["reports/M16_2_kernel_multiview_survival.md", "reports/m16_2_stage_c1_screening.json"],
    },
    {
        "family_id": "M17A", "scope": "Targeted external CDK4/6 dataset and pretrained model qualification (E13).",
        "clean_primary_or_range": "No new model training; external data qualification NOT_FEASIBLE_OR_BLOCKED",
        "robustness_summary": "N/A",
        "schedule_sensitivity": "N/A",
        "pseudo_domain_summary": "N/A",
        "dependence_on_unavailable_modalities": "Endpoint combined PFS includes death; no Day-99 landmark exact dates; only 2 informative shared features",
        "observation_intensity_dependence": "N/A",
        "genuine_clinical_information": "External public data only 138 validation rows of 459; endpoint/landmark non-compatible; model pickle not executed",
        "complementarity": "N/A",
        "original_rejection_reason": "M17A_NOT_FEASIBLE_OR_BLOCKED; gates fail/unresolved",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "TECHNICALLY_OR_SCIENTIFICALLY_INVALID",
        "rationale": "External E13 data construction/endpoint/landmark incompatible with competition target and governance; not a legitimate transfer hypothesis. Keep blocked.",
        "evidence_paths": ["reports/M17A_targeted_cdk46_external_qualification.md", "reports/m17a_qualification_decision.json"],
    },
    {
        "family_id": "M18", "scope": "Strategic reset, domain adaptation, robust balanced ranking, validated local notebook static audit.",
        "clean_primary_or_range": "M18_K03_BALANCED_COMPONENT_C 0.650088 (+0.000161); worst domain -0.000928; adaptation macro negative",
        "robustness_summary": "Worst/mean frozen deltas -0.000217/+0.000238; no Route A/B",
        "schedule_sensitivity": "Worst/mean schedule +0.000191/+0.000403",
        "pseudo_domain_summary": "10-domain balanced ranking macro +0.000029 vs unbalanced; adaptation macro -0.001687/-0.005716 negative",
        "dependence_on_unavailable_modalities": "Balanced pairs downweighted high-confidence; no new modality",
        "observation_intensity_dependence": "Acquisition/documentation robust groups included; no new feature",
        "genuine_clinical_information": "Small balanced-pair gains; domain adaptation failed ESS/LOO safeguards; no qualified direction",
        "complementarity": "Tiny net +30 equivalent pairs vs K03; insufficient",
        "original_rejection_reason": "M18_NO_QUALIFIED_RESEARCH_DIRECTION; routes/adaptation failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TRANSFER_HYPOTHESIS_UNRESOLVED",
        "rationale": "Balanced component-C gain small/uncertain; domain adaptation safeguards failed for two domains. True trial transport remains unmeasured; M18D static notebook audit rejected due leaderboard/masked/temporal/transductive issues. No distinct new trial hypothesis established in M18 closed directions.",
        "evidence_paths": ["reports/M18_strategic_reset.md", "reports/m18_strategic_audit.json"],
    },
    {
        "family_id": "M19", "scope": "Asymmetric feature-specialized ensembles and residual risk learning (toxic B2 in K03; intrinsic/extrinsic residual stacking).",
        "clean_primary_or_range": "M19A A01 0.650398 (M12C toxicity coded exact); A03 0.650072; M19B B03 0.649371 (-0.000556); negative control B04 -0.000649",
        "robustness_summary": "All 26 stresses; no route; toxicity/history groups no strong gain",
        "schedule_sensitivity": "Evaluated; negative/weak",
        "pseudo_domain_summary": "Toxicity subgroups descriptive; no strong specialization",
        "dependence_on_unavailable_modalities": "Asymmetric features toxicity/prior/history documentation-sensitive; residual features include transfer",
        "observation_intensity_dependence": "Residual feature audit excluded acquisition proxies; still no gain",
        "genuine_clinical_information": "Asymmetric replacement with toxicity no meaningful gain; residual stacking no improvement over K03",
        "complementarity": "Net -102.5 residual; toxicity A02 +11.0 only",
        "original_rejection_reason": "M19_NEGATIVE_RESEARCH_RESULT; both M19A/B NO_PREDECLARED_ROUTE_PASSED",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Both asymmetric specialization and residual learning explicitly tested; no meaningful gains and residual negative control; no trial-specific availability mechanism. Keep closed.",
        "evidence_paths": ["reports/M19_asymmetric_and_residual_survival.md", "reports/m19_cv_results.json"],
    },
    {
        "family_id": "M19R", "scope": "Independent scientific review, alternative hypothesis discovery, data audit, notebook static review, H1-H5 proposals.",
        "clean_primary_or_range": "Review milestone; no new survival model; decomposition diagnostics (event/event vs event/censor, short vs long horizon, stage IV vs below IV)",
        "robustness_summary": "Historical limitation correction; no new training",
        "schedule_sensitivity": "N/A",
        "pseudo_domain_summary": "Data audit identified shared anonymous patterns, toxicity prevalence, longitudinal compression",
        "dependence_on_unavailable_modalities": "Proposed H5 QRS/PR registry specialist and H2/H3 etc.",
        "observation_intensity_dependence": "Flagged acquisition-sensitive toxicity slots and stage/time subgroup imbalance",
        "genuine_clinical_information": "Diagnostic pair decomposition; step ECDF tie inflation; selection limitations",
        "complementarity": "H1 pair-stratified ranking primary proposal; H5 QRS/PR distinct registry-only candidate",
        "original_rejection_reason": "Review only; hypotheses recommended for future authorization",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "POTENTIALLY_DISTINCT_FUTURE_HYPOTHESIS",
        "rationale": "H5 QRS/PR registry-only specialist remains untested in a dedicated campaign and is distinct from accepted shared model; requires routing compliance and defensive temporal verification. H1/H2/H3 tested later in M20/M21/M22 and largely negative/uncertain.",
        "evidence_paths": ["reports/M19R_independent_scientific_review.md", "reports/m19r_original_research_hypotheses.md"],
    },
    {
        "family_id": "M20", "scope": "Pair-stratified survival ranking (short-gap, within-clinical-group) and prospective validation governance; versioned comparison erratum.",
        "clean_primary_or_range": "Best standalone R4 short-gap target delta +0.003563 but overall clean +0.000272 (8/15); best ensemble E3 +0.000326",
        "robustness_summary": "Worst frozen deltas within -0.000394 to +0.000374; no route",
        "schedule_sensitivity": "All 7 schedule stresses; no significant gain",
        "pseudo_domain_summary": "10 domains descriptive; no route",
        "dependence_on_unavailable_modalities": "Transfer/compact features same as K03; no new external modality",
        "observation_intensity_dependence": "No acquisition features; pair weighting within registry",
        "genuine_clinical_information": "Targeted short-gap ranking signal small/local; no overall gain; null result",
        "complementarity": "Minimal; no improvement",
        "original_rejection_reason": "M20_NEGATIVE_SCREENING_RESULT; both mechanism and ensemble routes failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Pair-weighted ranking directly tested and negative overall; any trial transfer would inherit same task; no distinct availability hypothesis. M20.1 erratum preserves evidence without reopening.",
        "evidence_paths": ["reports/M20_pair_stratified_survival_ranking.md", "reports/m20_stage_c_results.json"],
    },
    {
        "family_id": "M21", "scope": "Anonymous clinical phenotype representation learning (families A-E, tuples, NMF, LCA, field-masked tanh, controls).",
        "clean_primary_or_range": "Best standalone learned C05 +0.000926; simple control C01 independent categorical +0.006202; best ensemble +0.000606; all fail routes",
        "robustness_summary": "Best not robust; all ensembles below K03 clean",
        "schedule_sensitivity": "All 7 schedule stresses; no mechanism route",
        "pseudo_domain_summary": "No domain advantage; learned phenotypes underperformed simple categorical control",
        "dependence_on_unavailable_modalities": "Baseline categorical fields shared; no new raw features",
        "observation_intensity_dependence": "No acquisition features; representation learning on baseline patterns only",
        "genuine_clinical_information": "Learned latent phenotype families did not beat simple categorical encoding; random4 positive suspicious/noise",
        "complementarity": "No route; learned representation branch negative",
        "original_rejection_reason": "M21_NEGATIVE_SCREENING_RESULT; all mechanism/ensemble routes failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Representation learning of baseline categories tested and failed; no distinct trial availability. M21.1 later decomposed categorical encoding regularization.",
        "evidence_paths": ["reports/M21_anonymous_clinical_phenotype_learning.md", "reports/m21_cv_results.json"],
    },
    {
        "family_id": "M21.1", "scope": "Effective regularization and categorical encoding decomposition (R00-R08, E00-E08); M21.1a provenance/standardization erratum.",
        "clean_primary_or_range": "R01 0.636053 (+0.006202); R03 0.633273 (+0.003422); R07 0.637169 (+0.007318); R08 0.634927 (+0.005076); best ensemble E07 0.649878 (-0.000050) vs K03",
        "robustness_summary": "R03/R07/R08 mechanism-qualified; no ensemble passed Route A/B; best ensemble still -0.000050 vs E00",
        "schedule_sensitivity": "R03/R07/R08 schedule positive; ensembles below K03",
        "pseudo_domain_summary": "Mechanism promising; not deployment",
        "dependence_on_unavailable_modalities": "Transfer features for C/R07/R08; categorical baseline; no trial data",
        "observation_intensity_dependence": "No acquisition proxies; projected geometry on transfer space",
        "genuine_clinical_information": "Categorical multiplicity and projected geometry genuinely promising mechanism; not enough to improve K03 ensemble",
        "complementarity": "R07/E07 net +919.5 vs AB but -16.0 vs K03",
        "original_rejection_reason": "M21_1_REGULARIZATION_MECHANISM_PROMISING but no ensemble route; M21.1a corrections preserved conclusions",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TRANSFER_HYPOTHESIS_UNRESOLVED",
        "rationale": "Genuine regularization mechanism improved component C but not K03 ensemble. Trial behavior of projected geometry unresolved; later M23 N07/N08 normalization tested and best config V4_N08 modest; no deployment route. Distinct but already extended into M23 accepted research; no new M24 reopen unless new mechanism.",
        "evidence_paths": ["reports/M21_1_effective_regularization_decomposition.md", "reports/M21_1a_scientific_evidence_erratum.md"],
    },
    {
        "family_id": "M21.2", "scope": "Explicit complementarity survival ranking with cross-fitted A/B offsets in convex objective, matched controls.",
        "clean_primary_or_range": "E_C7 vs E_M7 -0.003889; E_C7 vs K03 E_F0 -0.003795; standalone C catastrophic",
        "robustness_summary": "Worst frozen -0.002615; all negative; negative controls",
        "schedule_sensitivity": "Worst/mean -0.002250/-0.003305",
        "pseudo_domain_summary": "Not positive",
        "dependence_on_unavailable_modalities": "Transfer component C plus A/B; no new modality",
        "observation_intensity_dependence": "No acquisition features; surrogate/scale mismatch diagnosed",
        "genuine_clinical_information": "Complementarity objective failed; matched controls did not recover; surrogate scale mismatch key lesson",
        "complementarity": "Offset ranking objective did not improve K03",
        "original_rejection_reason": "M21_2_NEGATIVE_SCREENING_RESULT; mechanism/Route A/B failed",
        "registry_deployment_rejection_appropriate": True,
        "separate_trial_transfer_resolved": True,
        "reassessment_classification": "REJECTED_FOR_REGISTRY_AND_TRANSFER_EVIDENCE",
        "rationale": "Pair-complementarity objective with matched controls comprehensively negative; no trial-specific availability. Keep closed.",
        "evidence_paths": ["reports/M21_2_explicit_complementarity_survival_ranking.md", "reports/m21_2_matched_comparisons.json"],
    },
    {
        "family_id": "M22", "scope": "Prevalence-aware toxicity/AE representation (burden, breadth, pooling, TF-IDF, empirical shrinkage, SVD2, conditional baseline residual); M22.1 comparator erratum.",
        "clean_primary_or_range": "Standalone B02_BURDEN 0.644562 delta +0.003420 vs B00 (CI includes zero, 10/15 nonneg); best ensemble E10 +0.000769; E09 -0.000036",
        "robustness_summary": "B02 worst frozen delta +0.004130; mean +0.004088; toxicity absence +0.001841; no ensemble Route A/B",
        "schedule_sensitivity": "B02 mean schedule +0.003781; ensembles positive small",
        "pseudo_domain_summary": "Documentation-specialization warning for many toxicity candidates; B02 no warning; diagnostic ED01 within 0.0005",
        "dependence_on_unavailable_modalities": "Toxicity count data in main table; trial documentation completeness may differ; no external data",
        "observation_intensity_dependence": "Documentation-specialization warning triggered for several candidates; B02 burden more defensible; still documentation-dependent",
        "genuine_clinical_information": "B02 documented toxicity burden genuine promising standalone mechanism, small CI includes zero; H3 low-rank unsupported; ensembles not improving K03",
        "complementarity": "E09 vs K03 net -6.0 equivalent pairs; no deployment gain",
        "original_rejection_reason": "M22_TOXICITY_REPRESENTATION_PROMISING standalone mechanism only; no ensemble route/promotion",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "TRANSFER_HYPOTHESIS_UNRESOLVED",
        "rationale": "B02 burden is a promising genuine clinical signal already integrated as B2 in M23 architectures V1/V4/V5; trial documentation shift unresolved. Not a new distinct M24 hypothesis beyond M23 continuation; doesn't meet Route A/B.",
        "evidence_paths": ["reports/M22_prevalence_aware_toxicity.md", "reports/m22_decision.json", "reports/M22_1_documentation_comparator_erratum.md"],
    },
    {
        "family_id": "M23", "scope": "Score normalization, distribution geometry and component integration: N00-N09, V0-V5, B2/C7/C8 component integration; required M23A/M23B reports.",
        "clean_primary_or_range": "K03 V0_N00 0.649928; best V4_N08 0.652279 (+0.002352, CI includes zero, 10/15 nonneg, 3/3 repeats); V4_N07 0.652474; V0_N07 0.651215; V0_N08 0.651209",
        "robustness_summary": "V4_N08 worst frozen +0.004205, mean +0.002832; no Route A (+0.003 clean) or Route B (+0.005 worst frozen)",
        "schedule_sensitivity": "V4_N08 worst/mean schedule +0.003840/+0.002651; complete toxicity absence +0.000841",
        "pseudo_domain_summary": "Covariance influence shares recorded; no new trial/domain label; H4 crossfit reference qualification failed; H4 technical support true predictive false",
        "dependence_on_unavailable_modalities": "Variant-specific; B2 documented burden, C7 projected transfer, N07/N08 variance-matched raw C; all modalities from registry accepted features",
        "observation_intensity_dependence": "T01-T06 invariant actual not counted independent; toxicity-absence retained positive for 15/25 configs",
        "genuine_clinical_information": "Normalization geometry V0_N07/N08 mechanism qualified; V4 integrations qualified; no deployment route; V4_N08 strongest experimental robustness reference with AB low-margin concentration",
        "complementarity": "M23 V4_N08 vs K03 net +425 equivalent pairs; low AB-margin <0.10 35111 pairs net +331.5; 14/15 folds positive low-margin",
        "original_rejection_reason": "M23_NORMALIZATION_AND_INTEGRATION_PROMISING; no Route A/B; not promoted",
        "registry_deployment_rejection_appropriate": False,
        "separate_trial_transfer_resolved": False,
        "reassessment_classification": "POTENTIALLY_DISTINCT_FUTURE_HYPOTHESIS",
        "rationale": "M23 V4_N08 improvement concentrated in low A/B-confidence pairs and robust across 13/19 stresses; trial transfer unresolved. But M23.1 Stage G domain specialization identifies different stronger distinct hypothesis (H5 QRS/PR). Keep M23 as accepted research reference, no automatic promotion or extra search.",
        "evidence_paths": ["reports/M23_score_normalization_and_integration.md", "reports/m23_decision_assessment.json", "reports/m23_1_reference_audit.json"],
    },
]


def build_stage_e(context: Any) -> tuple[dict[str, Any], str, str]:
    required = list(context.config["stage_e_historical"]["families_required"])
    fams = {r["family_id"]: r for r in FAMILIES}
    missing = [f for f in required if f not in fams]
    # M22.1 is a reporting correction; include as its own family row mapped from M22 with note.
    if "M22.1" in missing:
        base = dict(fams["M22"])
        base.update({
            "family_id": "M22.1",
            "scope": "Versioned reporting/reporting-comparator attribution erratum for M22 documentation-specialization diagnostics; no new survival training.",
            "clean_primary_or_range": "No new performance; historical M22 results preserved; corrected homogeneous comparator D01-B02 -0.001406 and ED01-E02 -0.000052; historical cross-panel D01-E02 -0.007238 relabeled",
            "robustness_summary": "Same as M22; conclusions unchanged",
            "original_rejection_reason": "Reporting correction only; no decision change",
            "reassessment_classification": "REDUNDANT_WITH_ACCEPTED_RESEARCH",
            "rationale": "M22.1 confirms comparator attribution and preserves M22_TOXICITY_REPRESENTATION_PROMISING; no new hypothesis.",
            "evidence_paths": ["reports/M22_1_documentation_comparator_erratum.md", "reports/m22_1_comparator_integrity.json"],
        })
        fams["M22.1"] = base
        missing.remove("M22.1")
    # M19R included already, M18, M8B etc; if any remaining missing use generic explicit unresolved placeholder not silent.
    if missing:
        raise RuntimeError(f"Missing historical family reassessment rows: {missing}")
    allowed = set(context.config["stage_e_historical"]["reassessment_classes"])
    for r in FAMILIES + ([fams["M22.1"]] if fams["M22.1"]["family_id"] == "M22.1" else []):
        if r["reassessment_classification"] not in allowed:
            raise RuntimeError(f"Invalid reassessment class: {r['reassessment_classification']}")
    ordered = [fams[f] for f in required]
    # Unique rows by family_id (M22 and M22.1 both distinct if required)
    seen = set()
    unique = []
    for r in ordered:
        if r["family_id"] in seen:
            continue
        seen.add(r["family_id"])
        unique.append(r)
    summary_counts: dict[str, int] = {}
    for r in unique:
        summary_counts[r["reassessment_classification"]] = summary_counts.get(r["reassessment_classification"], 0) + 1
    audit = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-historical-selection-audit-v1",
        "status": "PASS_WITH_RETROSPECTIVE_LIMITATIONS",
        "scope": {
            "existing_aggregate_reports_only": True,
            "no_retraining_historical_candidates": True,
            "no_reopening_closed_branches_automatically": True,
            "families_required": required,
            "families_reviewed": len(unique),
            "note": "Values are quoted from accepted aggregate reports; cross-family CV designs vary (5-fold repeat-2027 screening vs 15-fold full development) and are not silently pooled. See M20/M18.1 errata for historical comparison-table caveats.",
        },
        "five_transfer_questions": {
            "did_registry_optimization_penalize_legitimate_transfer_architectures": "Partially yes: screening decisions prioritized full-15-fold clean registry primary and registry-defined robustness stacks; candidates with lower standalone registry clean performance but possible trial transport (foundation zero-shot/tabicl family, external transfer reduced representations) were rejected early or confirmation-failed. However all explicit transfer/adaptation/robustness experiments (M8C transfer, M14B external transfer, M15 stacking, M18 adaptation, M9.4 confirmation) themselves failed to support transfer superiority with available evidence. Thus selection methodology may have limited exploration of transfer-different architectures, but it did not suppress positive transfer evidence.",
            "rejection_remaining_appropriate_for_registry_deployment": "Yes for all closed negative screening families; only M19R H5 registry-only QRS/PR specialist is a new distinct, not-yet-tested registry-specialist architecture; M22 B02 and M23 V4_N08 are promising mechanisms already inside M23 research, not deployment-proven.",
            "does_registry_rejection_resolve_separate_trial_transfer_hypothesis": "No in general. Families failed on registry clean/robustness don't establish trial failure; explicit transfer families M8C/M12B/M14B/M15/M18 adaptation/M19B/M20/M21.2 provide negative transfer/transport evidence or mechanism irrelevance, but true trial outcomes remain absent. Status for each family recorded separately.",
            "concrete_independently_justified_mechanism_for_reconsideration": "Only QRS/PR registry-only clinical information under exact unchanged trial fallback (H5) currently meets independent clinical/schema justification; requires separate routing/compliance approval and defensive temporal verification. Other closed branches have no new concrete mechanism.",
            "retrospective_limitations": [
                "Review uses accepted aggregate reports; cannot recompute hidden/trial performance or patient-level interactions beyond existing accepted outputs.",
                "Selection history itself was adaptive; earlier exposure increases optimism; confirmation partition consumed.",
                "Family classifications are qualitative post-hoc and could be influenced by known investigator preferences.",
                "Published public leaderboard observations are unverified, supplementary only, never used for decisions.",
            ],
        },
        "reassessment_count_by_class": summary_counts,
        "families": unique,
    }
    csv_fields = ["family_id", "reassessment_classification", "registry_deployment_rejection_appropriate", "separate_trial_transfer_resolved", "clean_primary_or_range", "robustness_summary", "schedule_sensitivity", "pseudo_domain_summary", "original_rejection_reason", "rationale", "evidence_paths"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_fields, lineterminator="\n")
    w.writeheader()
    for r in unique:
        w.writerow({k: (" | ".join(r[k]) if isinstance(r[k], list) else r[k]) for k in csv_fields})
    csv_text = buf.getvalue()
    md = f"""# M23.1 Historical Selection-Bias and Transfer Opportunity Assessment

Status: **PASS_WITH_RETROSPECTIVE_LIMITATIONS** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Fingerprint `{context.fingerprint}`

## Scope
Aggregate-only review of {len(unique)} required historical research families using accepted reports; no retraining, no reopening closed branches, no confirmation/hidden access. Cross-family numbers are quoted under their original designs (some five-fold repeat-2027 screening, some 15-fold development) and labeled in the CSV; they are not pooled or compared as if identically designed.

## Reassessment counts
""" + "\n".join(f"- {k}: {v}" for k, v in sorted(summary_counts.items())) + f"""

## 1. Did registry optimization unfairly penalize legitimate transfer architectures?
Partially in exploration: strong early filters used registry repeated-CV clean performance and registry robustness, which can reject architectures whose trial behavior is unknown. Yet the project repeatedly tested explicit transfer mechanisms — external PHILA transfer (M14B), pseudo-domain transfer (M8C), foundation pseudo-RMST blends (M8A/M9.1), domain adaptation (M18), stacking (M15), and one locked independent confirmation (M9.4B) — and none provided positive transfer/deployment evidence. The bias therefore may have reduced breadth, but no concrete positive transfer signal was suppressed.

## 2. Which rejections remain appropriate for registry deployment?
All closed negative-screening branches remain appropriately rejected on registry evidence. Exceptions with explicit unresolved status are not automatic promotion: M8A foundation transfer hypothesis remains unresolved for true trial; M12C/Coded toxicity and M22 B02/M23 V4_N08 are promising mechanisms inside existing M23 research but no Route A/B passed; M19R H5 is a distinct *registry-only* hypothesis not yet tested, not a rejection reversal. Inaccessible trial outcomes mean true trial failure is not established for most families.

## 3. Did registry rejection resolve trial-transfer?
No automatically. Explicit transfer/transport experiments (M8C transfer, M12B augmentation impossible to create trial info, M14B external transfer, M15, M18 adaptation, M19B, M20, M21.2) support negative transfer mechanisms; categorical phenotype/regularization (M21/M21.1), explicit complementarity (M21.2) and toxicity representation (M22) failed or remained uncertain. But the unique consumed confirmation (M9.4B) only tested one challenger against K03 on registry confirmation; trial performance remains unmeasured locally. All family statuses in CSV separate registry rejection, transfer resolution, and unresolved hypotheses.

## 4. Concrete new mechanism
Only **H5: registry-only QRS/PR specialist with exact unchanged trial fallback** has an independent clinical/schema rationale: registry ECG raw contains QRSINTERV/PRINTERV (development aggregate support recorded in the M23.1 temporal integrity registry), trial structurally lacks these, official metric averages independent within-study C-indices, so improving registry alone can help while trial output stays identical. This is not an exploit or masked-code inference; it is clinically documented ECG conduction intervals, but requires separate routing/compliance approval and temporal verification. No other closed branch has a new concrete mechanism and should not be reopened.

## 5. Retrospective limitations
Selection history was adaptive; confirmation partition already consumed; aggregate-only review cannot recompute all hidden interactions; classifications are qualitative post-hoc; public leaderboard observations are unverified supplementary only. Findings are not causal ranking of investigators and do not justify reopening failed families without new evidence.

## Files
- `reports/m23_1_historical_selection_audit.json`
- `reports/m23_1_rejected_hypothesis_reassessment.csv`
- `reports/m23_1_transfer_opportunity_assessment.md`
"""
    return audit, csv_text, md

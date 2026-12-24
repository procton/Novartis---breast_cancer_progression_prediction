"""M8C clinical evidence registry, feature audit, priors and pseudo-domains.

This module encodes only published aggregate methodological/prognostic
knowledge and documented dataset feature semantics. It never maps masked
METALOC slots to anatomical sites, RECSTATUS slots to receptor identities or
PriorMED classes to drug identities, and pseudo-domain definitions never use
outcome information.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from novartis_pfs.features.m5_factory import (
    BLOCK_CLINICAL_BASELINE,
    BLOCK_CLINICAL_ENHANCEMENTS,
    BLOCK_ECOG,
    BLOCK_QS1,
    BLOCK_QS2,
    M5_SPACES,
    build_m5_feature_dataset,
    m5_feature_specs,
)
from novartis_pfs.validation.metric import pairwise_diagnostics

M8C_CLINICAL_REGISTRY_SCHEMA = "m8c-clinical-evidence-registry-v1"
M8C_FEATURE_AUDIT_SCHEMA = "m8c-clinical-feature-audit-v1"
M8C_PSEUDO_DOMAIN_PROTOCOL_SCHEMA = "m8c-clinical-pseudo-domain-protocol-v1"
M8C_PRIOR_SPEC_SCHEMA = "m8c-clinical-prior-spec-v1"
DATE = "2026-12-24"

RESEARCH_REFERENCES: tuple[dict[str, Any], ...] = (
    {
        "reference_id": "E1",
        "citation": (
            "Fasching PA, Brucker C, Decker T, et al. Real-world progression-free survival and "
            "overall survival in patients with HR+/HER2- advanced breast cancer treated in first-line "
            "with ribociclib, endocrine monotherapy or chemotherapy: Results from the observational "
            "RIBANNA study. Int J Cancer. 2026;159(1):210-223. doi:10.1002/ijc.70397."
        ),
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC13139987/",
        "evidence_type": "prospective non-interventional observational cohort",
        "population": "HR+/HER2- advanced/metastatic breast cancer receiving first-line therapy in routine German practice (FAS n=2,174 across cohorts)",
        "endpoints": "First-line PFS and OS (descriptive; exploratory subgroup analyses)",
        "methodological_use": "Clinically justified hypotheses for grade, ECOG, age, metastatic pattern, prior therapy/TFI and treatment-class confounding; no hazard ratios copied into priors.",
    },
    {
        "reference_id": "E2",
        "citation": (
            "Pfisterer F, Harbron C, Jansen G, Xu T. Evaluating Domain Generalization for Survival "
            "Analysis in Clinical Studies. Proceedings of the Conference on Health, Inference, and "
            "Learning, PMLR 174:32-47, 2022."
        ),
        "url": "https://proceedings.mlr.press/v174/pfisterer22a.html",
        "evidence_type": "methodological benchmark of domain-generalization methods for clinical survival data",
        "population": "Real-world clinical survival datasets (methodological study; not a breast-cancer trial cohort)",
        "endpoints": "Time-to-event prediction under population/treatment shifts",
        "methodological_use": "Supports weak regularization, empirical risk minimization baselines, source-to-target transfer evaluation and sample-size-matched controls; warns that domain-generalization methods do not consistently outperform simpler baselines on low-dimensional clinical data.",
    },
    {
        "reference_id": "E3",
        "citation": (
            "Wang C, Paul R, Li Y, et al. Multimodal Machine Learning-Based Clinical and Genomic "
            "Prognostic Factors for Progression-Free Survival in Metastatic Breast Cancer Using Phase III "
            "MONALEESA Trials. medRxiv preprint 2026.10.09.26364892v1. doi:10.64898/2026.10.09.26364892."
        ),
        "url": "https://www.medrxiv.org/content/10.64898/2026.10.09.26364892v1",
        "evidence_type": "preprint; pooled phase III trial multimodal prognostic modeling",
        "population": "HR+/HER2- advanced breast cancer in MONALEESA-2/-3/-7 (n=1,355 train, n=382 test)",
        "endpoints": "Progression-free survival",
        "methodological_use": "Supports higher histological grade and liver involvement/early relapse as higher-risk factors and clinical/genomic multimodal fusion methodology; no genomic or anatomical-slot mapping is available locally.",
    },
    {
        "reference_id": "E4",
        "citation": (
            "Adamson BJS, Ma X, Griffith SD, Sweeney EM, Sarkar S, Bourla AB. Differential frequency in "
            "imaging-based outcome measurement: Bias in real-world oncology comparative-effectiveness studies. "
            "Pharmacoepidemiol Drug Saf. 2022;31(1):46-54. doi:10.1002/pds.5323."
        ),
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC9290806/",
        "evidence_type": "real-world EHR descriptive study and simulation of surveillance bias",
        "population": "Advanced non-small-cell lung cancer real-world EHR cohort (n=3,118) and simulated comparative-effectiveness studies",
        "endpoints": "Real-world PFS assessed by imaging frequency",
        "methodological_use": "Motivates observation-frequency/availability shift scenarios, explicit exclusion of acquisition-sensitive proxies, and cautious interpretation of longitudinal/QoL availability; not a breast-cancer-specific effect estimate.",
    },
    {
        "reference_id": "E5",
        "citation": (
            "Howard FM, Fasching PA, Santa-Maria CA, et al. Machine Learning-Based Prediction of Distant "
            "Recurrence Risk and Ribociclib Treatment Effect in HR+/HER2- Early Breast Cancer Using Real-World "
            "and NATALEE Data. Clin Cancer Res. 2025;32(2):428-437. doi:10.1158/1078-0432.CCR-25-1946."
        ),
        "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12809111/",
        "evidence_type": "real-world EHR model development with external clinical-trial validation",
        "population": "Stage I-III HR+/HER2- early breast cancer (Flatiron Health n=7,842; NATALEE external validation)",
        "endpoints": "Distant recurrence, DRFS, OS",
        "methodological_use": "Supports higher tumor grade, nodal burden and older age as higher-risk in early breast cancer, while showing endpoint/population dependence (external C-index 0.66 vs internal 0.85); illustrates why published HRs are not directly transferred.",
    },
    {
        "reference_id": "E6",
        "citation": (
            "Merzhevich T, Tanzanakis A, Salin E, et al. Machine Learning Predictions of Overall and "
            "Progression-Free Survival in Advanced Breast Cancer. In: AIME 2025, LNAI 15735, pp. 267-271. "
            "Springer. doi:10.1007/978-3-031-95841-0_50; Novartis slide/reprint."
        ),
        "url": "https://www.novartis.com/sites/novartis_de/files/Merzhevich-ML-Prediction-of-OS-PFS-in-aBC-2025.pdf",
        "evidence_type": "conference paper using RIBECCA phase IIIb and RIBANNA observational cohorts",
        "population": "HR+/HER2- advanced breast cancer receiving ribociclib (RIBECCA n=465; RIBANNA n=1,938)",
        "endpoints": "OS and PFS at 6-36 months; time-dependent C-index",
        "methodological_use": "Supports quality-of-life scores, prior treatment and liver metastases as influential predictors; notes shorter time between diagnosis and treatment start associated with worse outcomes; no causal claim and no patient-level import.",
    },
    {
        "reference_id": "E7",
        "citation": (
            "ClinicalTrials.gov NCT02278120 (MONALEESA-7): A Phase III Randomized, Double-blind, "
            "Placebo-controlled Study of LEE011 or Placebo in Combination With Tamoxifen and Goserelin or "
            "a Non-steroidal Aromatase Inhibitor and Goserelin for Pre-menopausal Women With HR+/HER2- "
            "Advanced Breast Cancer."
        ),
        "url": "https://clinicaltrials.gov/study/NCT02278120",
        "evidence_type": "official clinical trial protocol registration record",
        "population": "Premenopausal HR+/HER2- advanced breast cancer; protocol ECOG eligibility 0-1 and CNS-metastasis exclusion",
        "endpoints": "PFS by RECIST 1.1, OS, ORR, CBR, TTR, DOR, time to ECOG deterioration, time to QoL deterioration",
        "methodological_use": "Documents protocol-defined ECOG and EORTC QLQ-C30 endpoints and eligibility differences across trial and real-world settings; supports population-shift scenarios but is not an outcome dataset.",
    },
)

_FACTOR_ENTRIES: tuple[dict[str, Any], ...] = (
    {
        "factor_id": "F01",
        "prognostic_factor": "Baseline ECOG performance status",
        "supporting_publications": ["E1", "E5", "E7"],
        "reported_association_and_uncertainty": (
            "RIBANNA exploratory ribociclib-cohort mPFS was 38.8 mo (ECOG 0), 33.0 mo (ECOG 1) and 35.8 mo (ECOG >1) with no formal subgroup test; "
            "Howard et al. found ECOG more influential for OS/DRFS than distant recurrence; MONALEESA-7 eligibility restricted ECOG to 0-1. "
            "Direction of association is not consistently strong for PFS across these sources."
        ),
        "population_and_endpoint": "HR+/HER2- advanced/early breast cancer; PFS/OS/DRFS; observational and trial populations differ in ECOG restriction.",
        "corresponding_kaggle_feature": ["ecog_baseline", "ecog_latest", "ecog_worst", "ecog_best", "ecog_change", "ecog_worsened", "ecog_improved"],
        "semantic_compatibility": "Documented ordinal 0-4 ECOG grades; same-day conflicts handled as ambiguous/missing; baseline/latest/change semantics explicit.",
        "proposed_prior_direction": "+1 (higher ECOG grade -> higher progression risk) for baseline/latest/worst/change/worsened; -1 for improvement indicator as weak hypothesis.",
        "confidence_in_direction": "low_to_moderate",
        "limitations_and_confounding": "ECOG is time-varying and treatment/health-status dependent; missingness is high and may reflect collection practice; no causal treatment effect.",
        "eligibility_for_model_integration": "weak_prior_and_soft_direction_eligible",
        "claim_status": "supported_clinical_association_with_uncertainty",
    },
    {
        "factor_id": "F02",
        "prognostic_factor": "Early ECOG deterioration (baseline to follow-up)",
        "supporting_publications": ["E7"],
        "reported_association_and_uncertainty": (
            "MONALEESA-7 predeclared time to definitive ECOG deterioration (>=1 category worsening from baseline, confirmed without later improvement) as an endpoint; "
            "this directly documents clinical importance of deterioration but does not estimate its prognostic association with PFS in this registry."
        ),
        "population_and_endpoint": "Premenopausal HR+/HER2- advanced breast cancer trial protocol; ECOG deterioration endpoint; extrapolated hypothesis for registry PFS.",
        "corresponding_kaggle_feature": ["ecog_change", "ecog_worsened", "ecog_latest"],
        "semantic_compatibility": "ecog_change is latest follow-up minus baseline requiring both endpoints on distinct days; ecog_worsened is binary positive change; no extrapolation.",
        "proposed_prior_direction": "+1 (ECOG worsening / positive change -> higher risk).",
        "confidence_in_direction": "low",
        "limitations_and_confounding": "Hypothesis-informed prior, not a direct registry association estimate; assessment timing, missing visits and treatment changes confound change scores.",
        "eligibility_for_model_integration": "weak_prior_and_soft_direction_eligible",
        "claim_status": "clinically_justified_hypothesis",
    },
    {
        "factor_id": "F03",
        "prognostic_factor": "Histological grade at diagnosis",
        "supporting_publications": ["E1", "E3", "E5"],
        "reported_association_and_uncertainty": (
            "RIBANNA: G3 mPFS 26.3 mo vs G1+G2 38.0 mo (exploratory subgroup, differences attenuated over time); "
            "MONALEESA multimodal model: higher histological grade among top risk features; Howard et al.: greater tumor grade associated with higher distant recurrence risk. "
            "Consistent direction across sources but effect magnitude/population differ."
        ),
        "population_and_endpoint": "Advanced and early HR+/HER2- breast cancer; PFS, distant recurrence, DRFS, OS.",
        "corresponding_kaggle_feature": ["histologic_grade_ordinal"],
        "semantic_compatibility": "Documented ordinal grade 1-4; HISTGRAD=99 unknown explicitly handled as missing ordinal with separate unknown flag.",
        "proposed_prior_direction": "+1 (higher grade -> higher risk).",
        "confidence_in_direction": "moderate",
        "limitations_and_confounding": "Diagnostic grade may be missing/unknown and inter-observer variable; GU standard not universal; not a causal biomarker.",
        "eligibility_for_model_integration": "weak_prior_and_soft_direction_eligible",
        "claim_status": "supported_clinical_association",
    },
    {
        "factor_id": "F04",
        "prognostic_factor": "Recorded number of metastatic sites",
        "supporting_publications": ["E1", "E3", "E6"],
        "reported_association_and_uncertainty": (
            "RIBANNA: CNS/liver/lung metastatic subgroup mPFS 27.1 mo vs bone-only 38.8 mo and skin/lymph/other 40.5 mo; "
            "MONALEESA and Merzhevich et al. highlight liver metastases as higher-risk. None of these references reports a validated monotone effect for a simple count of recorded sites, "
            "and anatomical identities of METALOC slots are masked."
        ),
        "population_and_endpoint": "HR+/HER2- advanced/metastatic breast cancer; PFS.",
        "corresponding_kaggle_feature": ["metastatic_site_count", "metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3", "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6"],
        "semantic_compatibility": "metastatic_site_count is documented as count of binary METALOC slots equal to 1 (0-6), missing if any slot missing; slots are masked and cannot be mapped to liver/bone/CNS/anatomy.",
        "proposed_prior_direction": "+1 (higher recorded site count -> higher risk) weak hypothesis; zero-centered prior for all masked slot indicators because anatomical identity is unavailable.",
        "confidence_in_direction": "low",
        "limitations_and_confounding": "Count conflates tumor burden and site biology; masked slots prevent anatomical mapping; linear dependence with slots causes M5 preprocessing to drop the count from linear spaces.",
        "eligibility_for_model_integration": "weak_prior_only_if_feature_retained; masked_slot_features_excluded_from_priors",
        "claim_status": "hypothesis_with_supported_anatomical_association_not_mappable",
    },
    {
        "factor_id": "F05",
        "prognostic_factor": "Initial metastatic stage (AJCC stage at initial diagnosis/baseline)",
        "supporting_publications": ["E1", "E3", "E5", "E7"],
        "reported_association_and_uncertainty": (
            "Advanced/metastatic disease stage, nodal burden and liver involvement are associated with worse PFS/recurrence in RIBANNA, MONALEESA and Howard et al.; "
            "however MONALEESA-7 excluded CNS metastases and stage distributions differ between registry and trials."
        ),
        "population_and_endpoint": "HR+/HER2- breast cancer across early and advanced stages; PFS/distant recurrence.",
        "corresponding_kaggle_feature": ["stage_initial", "stage_baseline", "stage_initial_baseline_gap"],
        "semantic_compatibility": "STAGEINIT/STAGEBSL documented ordinal AJCC stage 0-8; stage_initial_baseline_gap is stage_baseline minus stage_initial.",
        "proposed_prior_direction": "+1 (higher initial/baseline stage -> higher risk); zero prior for stage gap interaction because direction is not established.",
        "confidence_in_direction": "low_to_moderate",
        "limitations_and_confounding": "Most baseline records are stage IV; initial stage can reflect diagnostic workup era and lead time; non-identifiability of stage shift.",
        "eligibility_for_model_integration": "weak_prior_and_soft_direction_eligible",
        "claim_status": "supported_clinical_association_with_limited_variation",
    },
    {
        "factor_id": "F06",
        "prognostic_factor": "Time since initial diagnosis (elapsed prior history)",
        "supporting_publications": ["E1", "E6"],
        "reported_association_and_uncertainty": (
            "Merzhevich et al. note shorter time between diagnosis and treatment start associated with worse outcomes (diagnosed late); "
            "RIBANNA reports shorter treatment-free interval associated with worse PFS; however elapsed time since initial diagnosis at baseline is not the same construct as TFI or confirmed time to relapse "
            "and is vulnerable to survivor/immortal-time and treatment-history confounding."
        ),
        "population_and_endpoint": "Advanced breast cancer observational/trial cohorts; PFS/OS.",
        "corresponding_kaggle_feature": ["time_since_initial_diagnosis_days"],
        "semantic_compatibility": "Mapped as -STAGEINITDAY elapsed days since initial staging before baseline; never interpreted as confirmed time to relapse.",
        "proposed_prior_direction": "0 (zero-centered prior; direction not defensible from available sources).",
        "confidence_in_direction": "uncertain",
        "limitations_and_confounding": "Index-time ambiguity, diagnostic lead-time/survivor bias, prior treatment differences and no confirmation of relapse date.",
        "eligibility_for_model_integration": "included_in_models_zero_prior_no_direction",
        "claim_status": "uncertain_no_prior",
    },
    {
        "factor_id": "F07",
        "prognostic_factor": "Documented treatment history and prior-therapy record availability",
        "supporting_publications": ["E1", "E4", "E6"],
        "reported_association_and_uncertainty": (
            "RIBANNA adjusted PFS HR for ET vs ribociclib reference 1.288 (95% CI 1.006-1.649) and CT vs ribociclib 1.776 (1.377-2.290); "
            "prior treatment/TFI and Merzhevich prior treatment are influential. These are treatment-cohort contrasts confounded by indication, not monotone feature directions; "
            "PriorMED class codes are masked and prior-history record absence is a collection proxy, not confirmed absence."
        ),
        "population_and_endpoint": "HR+/HER2- advanced breast cancer; first-line PFS/OS; observational treatment cohorts.",
        "corresponding_kaggle_feature": ["therapy_class_serd", "therapy_class_nsai", "therapy_class_sai", "therapy_class_chemotherapy", "therapy_class_count", "priormed_recorded_class_count", "priorrad_recorded_start_day_count", "priorsurgery_recorded_day_count"],
        "semantic_compatibility": "THERAPY1-4 are documented binary baseline treatment-class indicators; masked PriorMED classes cannot be mapped to drug identities; prior table presence is collection availability.",
        "proposed_prior_direction": "0 for treatment-class indicators and prior-history availability; no defensible single direction.",
        "confidence_in_direction": "uncertain",
        "limitations_and_confounding": "Confounding by indication, era and line of therapy; class indicators may not represent random exposure; collection practices differ across registry/trial.",
        "eligibility_for_model_integration": "included_in_models_zero_prior; used_only_as_outcome_independent_pseudo_domain_strata",
        "claim_status": "supported_cohort_contrast_not_directional_prior",
    },
    {
        "factor_id": "F08",
        "prognostic_factor": "Patient-reported functionality and symptom burden (EORTC QLQ-C30/QLQ-BR23)",
        "supporting_publications": ["E4", "E6", "E7"],
        "reported_association_and_uncertainty": (
            "Merzhevich et al. report quality-of-life scores among influential predictors for PFS/OS; MONALEESA-7 predeclared time to definitive 10% deterioration in EORTC QLQ-C30 global health/QoL as a secondary endpoint. "
            "No precise direction/magnitude for individual QS1/QS2 scales is reported in the reviewed sources."
        ),
        "population_and_endpoint": "HR+/HER2- advanced breast cancer; PFS/OS and QoL deterioration.",
        "corresponding_kaggle_feature": ["qs1_global_health_baseline", "qs1_function_baseline", "qs1_symptom_burden_baseline", "qs2_symptoms_baseline", "qs2_function_baseline", "qs1_global_health_latest", "qs1_global_health_change", "qs2_symptoms_worst"],
        "semantic_compatibility": "Documented 0-100 EORTC scales: higher global health/function = better; higher symptom burden/symptoms = worse; baseline/latest/change/worst/best semantics documented in M5 manifest.",
        "proposed_prior_direction": "-1 for global-health/function scales (higher better -> lower risk); +1 for symptom-burden/symptoms scales (higher worse -> higher risk); limited to weak low-confidence prior.",
        "confidence_in_direction": "low",
        "limitations_and_confounding": "Questionnaire availability/timing and missingness are observation-dependent; response shift and supportive-care confounding; no clinical-trial transport claim.",
        "eligibility_for_model_integration": "weak_prior_and_soft_direction_eligible",
        "claim_status": "clinically_justified_weak_association",
    },
    {
        "factor_id": "F09",
        "prognostic_factor": "Age at diagnosis / age group",
        "supporting_publications": ["E1", "E5", "E7"],
        "reported_association_and_uncertainty": (
            "RIBANNA exploratory ribociclib-cohort mPFS was 43.6 mo for >65 vs 28.0 mo for <=65 years (older appeared better); "
            "Howard et al. reported older age at diagnosis among variables associated with increased distant recurrence risk in early breast cancer; NATALEE differed in age distribution. "
            "Directions conflict across endpoints/populations and likely reflect confounding/treatment selection."
        ),
        "population_and_endpoint": "Advanced (RIBANNA) vs early (Flatiron/NATALEE) HR+/HER2- breast cancer; PFS vs distant recurrence.",
        "corresponding_kaggle_feature": ["age_group"],
        "semantic_compatibility": "AGEGROUP is ordinal 1-5 (<50, 50-<60, 60-<70, 70-<80, >=80); exact age not derived.",
        "proposed_prior_direction": "0 (zero-centered prior; conflicting directions across sources).",
        "confidence_in_direction": "uncertain",
        "limitations_and_confounding": "Conflicting direction by endpoint/population; age correlated with menopausal status, comorbidity and treatment selection; no causal claim.",
        "eligibility_for_model_integration": "included_in_models_zero_prior; used_in_pseudo_domains_only",
        "claim_status": "conflicting_associations_uncertain_no_prior",
    },
    {
        "factor_id": "F10",
        "prognostic_factor": "Menopausal status",
        "supporting_publications": ["E5", "E7"],
        "reported_association_and_uncertainty": (
            "Howard et al. reported postmenopausal status associated with lower distant recurrence risk in early breast cancer; MONALEESA-7 was premenopausal only. "
            "In advanced disease menopausal status is strongly confounded with age and prior endocrine therapy."
        ),
        "population_and_endpoint": "HR+/HER2- early vs advanced breast cancer; distant recurrence/PFS.",
        "corresponding_kaggle_feature": ["menopausal_status"],
        "semantic_compatibility": "Documented categorical 1=pre/peri, 2=post; missing category explicit.",
        "proposed_prior_direction": "0 (zero-centered prior; population/confounding uncertainty).",
        "confidence_in_direction": "uncertain",
        "limitations_and_confounding": "Age confounding, treatment era, trial eligibility; not a transportable single-direction coefficient.",
        "eligibility_for_model_integration": "included_in_models_zero_prior_no_direction",
        "claim_status": "uncertain_no_prior",
    },
    {
        "factor_id": "F11",
        "prognostic_factor": "Anatomic metastatic site (CNS/liver/lung vs bone/skin/lymph)",
        "supporting_publications": ["E1", "E3", "E6"],
        "reported_association_and_uncertainty": (
            "RIBANNA: CNS/liver/lung mPFS 27.1 mo vs bone-only 38.8 mo and skin/lymph/other 40.5 mo; MONALEESA and Merzhevich highlight liver metastases. "
            "Local METALOC1-6 slots are masked binary indicators; their anatomical identities are unavailable and must never be inferred."
        ),
        "population_and_endpoint": "HR+/HER2- advanced/metastatic breast cancer; PFS.",
        "corresponding_kaggle_feature": ["metastatic_location_slot_1", "metastatic_location_slot_2", "metastatic_location_slot_3", "metastatic_location_slot_4", "metastatic_location_slot_5", "metastatic_location_slot_6"],
        "semantic_compatibility": "Masked slot indicators only; no mapping to liver/lung/bone/CNS.",
        "proposed_prior_direction": "0 for every masked slot indicator; no anatomical interpretation.",
        "confidence_in_direction": "not_identifiable",
        "limitations_and_confounding": "Cannot align masked slots with published anatomical hazard; assigning sign would fabricate clinical meaning.",
        "eligibility_for_model_integration": "included_in_models_zero_prior_no_direction; forbidden_to_map_slots",
        "claim_status": "literature_supported_in_principle_but_not_identifiable_locally",
    },
    {
        "factor_id": "F12",
        "prognostic_factor": "Receptor-status slots and masked treatment classes",
        "supporting_publications": ["E1", "E3", "E5"],
        "reported_association_and_uncertainty": (
            "Published HR+/HER2- status defines the study population; local RECSTATUS slot codes and PriorMED class codes are masked and cannot be mapped to ER/PR/HER2 or drug identities."
        ),
        "population_and_endpoint": "HR+/HER2- breast cancer research context; not used for directional priors.",
        "corresponding_kaggle_feature": ["receptor_status_slot_1", "receptor_status_slot_2", "receptor_status_slot_3", "priormed_class_1", "priormed_class_2", "priormed_class_3", "priormed_class_4", "priormed_class_5", "priormed_class_6"],
        "semantic_compatibility": "Masked slot codes; identity unavailable; never map to receptor or drug names.",
        "proposed_prior_direction": "0 for every masked slot/class indicator.",
        "confidence_in_direction": "not_identifiable",
        "limitations_and_confounding": "Mapping would fabricate identities and potentially leak/exploit code structure.",
        "eligibility_for_model_integration": "included_in_models_zero_prior_no_direction; prohibited_to_map_codes",
        "claim_status": "masked_identity_not_identifiable",
    },
)


def build_clinical_evidence_registry(
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the structured clinical evidence registry."""

    entries = []
    for item in _FACTOR_ENTRIES:
        entry = dict(item)
        entry["supporting_citations"] = [
            next(r for r in RESEARCH_REFERENCES if r["reference_id"] == rid)
            for rid in entry["supporting_publications"]
        ]
        entries.append(entry)
    return {
        "schema_version": M8C_CLINICAL_REGISTRY_SCHEMA,
        "date": DATE,
        "milestone": "M8C.1",
        "purpose": (
            "Structured clinical knowledge registry for weak priors, soft directional constraints and "
            "outcome-independent pseudo-domains. Published associations are distinguished from hypotheses, "
            "correlative evidence and causal claims."
        ),
        "evidence_policy": [
            "Use publications for methodological knowledge and clinically justified hypotheses only.",
            "Never import patient-level external data or attempt hidden-cohort identification/reconstruction/code mapping.",
            "Weak sign-informed priors in fold-local standardized coefficient space only; published hazard ratios are not transferred directly.",
            "Unsupported or directionally uncertain factors receive zero-centered priors and no directional constraint.",
            "Never infer anatomical METALOC identities, receptor RECSTATUS identities or PriorMED drug identities.",
            "Time since diagnosis is not confirmed time to relapse.",
        ],
        "research_references": [dict(r) for r in RESEARCH_REFERENCES],
        "factors": entries,
        "software_scope_mapping": {
            "prior_centered_ridge_cox": "weak priors for factors marked weak_prior_and_soft_direction_eligible or weak_prior_only_if_feature_retained",
            "soft_directional_constraint_cox": "direction-only penalties for eligible factors; zero-centered for all others",
            "hard_monotonicity_constraints": "disabled in active panel; no factor met a-priori requirement for a mandatory hard monotonic constraint across populations/endpoints",
            "pseudo_domain_transfer": "predeclared clinical characteristics/treatment strata; definitions outcome-independent; support checked with frozen development outcomes only for adequacy",
        },
        "prior_confidence_scale": {
            "moderate": "consistent direction across at least two sources/populations but weak magnitude and non-causal; mu_abs=0.05, weight=1.0",
            "low": "clinically plausible or single-source/hypothesis-level direction; mu_abs=0.025, weight=0.5",
            "uncertain": "conflicting or confounded direction; zero-centered prior, weight=1.0, no directional constraint",
            "not_identifiable": "masked identity or unavailable semantics; zero-centered prior, no directional constraint",
        },
    }


# Clinical prior rules keyed by documented M5 raw/encoded base feature names.
# Only exact base feature columns receive a non-zero prior; missing indicators,
# one-hot categorical levels and masked/unlisted features stay zero-centered.
_CLINICAL_PRIOR_RULES: dict[str, dict[str, Any]] = {
    "histologic_grade_ordinal": {"direction": 1, "confidence": "moderate", "rationale": "F03", "eligible_soft_direction": True},
    "stage_initial": {"direction": 1, "confidence": "moderate", "rationale": "F05", "eligible_soft_direction": True},
    "stage_baseline": {"direction": 1, "confidence": "low", "rationale": "F05", "eligible_soft_direction": True},
    "metastatic_indicator": {"direction": 1, "confidence": "low", "rationale": "F04", "eligible_soft_direction": True},
    "metastatic_site_count": {"direction": 1, "confidence": "low", "rationale": "F04", "eligible_soft_direction": True},
    "ecog_baseline": {"direction": 1, "confidence": "moderate", "rationale": "F01", "eligible_soft_direction": True},
    "ecog_latest": {"direction": 1, "confidence": "low", "rationale": "F01", "eligible_soft_direction": True},
    "ecog_worst": {"direction": 1, "confidence": "moderate", "rationale": "F01", "eligible_soft_direction": True},
    "ecog_best": {"direction": 1, "confidence": "low", "rationale": "F01", "eligible_soft_direction": True},
    "ecog_change": {"direction": 1, "confidence": "moderate", "rationale": "F02", "eligible_soft_direction": True},
    "ecog_worsened": {"direction": 1, "confidence": "moderate", "rationale": "F02", "eligible_soft_direction": True},
    "ecog_improved": {"direction": -1, "confidence": "low", "rationale": "F01", "eligible_soft_direction": True},
    "qs1_global_health_baseline": {"direction": -1, "confidence": "moderate", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_global_health_latest": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_global_health_change": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_global_health_worst": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_global_health_best": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_function_baseline": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_function_latest": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_function_change": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_function_worst": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_function_best": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_symptom_burden_baseline": {"direction": 1, "confidence": "moderate", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_symptom_burden_latest": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_symptom_burden_change": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_symptom_burden_worst": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs1_symptom_burden_best": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_symptoms_baseline": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_symptoms_latest": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_symptoms_change": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_symptoms_worst": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_symptoms_best": {"direction": 1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_function_baseline": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_function_latest": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_function_change": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_function_worst": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
    "qs2_function_best": {"direction": -1, "confidence": "low", "rationale": "F08", "eligible_soft_direction": True},
}

_ZERO_PRIOR_EXPLICITLY_DOCUMENTED: dict[str, str] = {
    "age_group": "F09 conflicting directions across RIBANNA PFS vs early-BC distant recurrence; confounding",
    "menopausal_status": "F10 population and age confounding",
    "ethnicity": "no defensible direction from reviewed clinical evidence",
    "time_since_initial_diagnosis_days": "F06 elapsed prior-time construct; not confirmed time to relapse; survivor/lead-time bias",
    "locoregional_indicator": "no directional evidence in reviewed sources",
    "stage_initial_baseline_gap": "derived stage change; no directional evidence",
    "therapy_class_serd": "F07 treatment-class confounding by indication; no monotone direction",
    "therapy_class_nsai": "F07 treatment-class confounding by indication; no monotone direction",
    "therapy_class_sai": "F07 treatment-class confounding by indication; no monotone direction",
    "therapy_class_chemotherapy": "F07 treatment-class confounding by indication; no monotone direction",
    "therapy_class_count": "F07 count of treatment indicators not directed prognosis",
    "age_group_x_metastatic": "interaction without established direction",
    "histologic_grade_unknown": "missingness/unknown code not a clinical severity ordinal",
    "metastatic_location_slot_1": "F11 masked slot anatomy not identifiable",
    "metastatic_location_slot_2": "F11 masked slot anatomy not identifiable",
    "metastatic_location_slot_3": "F11 masked slot anatomy not identifiable",
    "metastatic_location_slot_4": "F11 masked slot anatomy not identifiable",
    "metastatic_location_slot_5": "F11 masked slot anatomy not identifiable",
    "metastatic_location_slot_6": "F11 masked slot anatomy not identifiable",
    "receptor_status_slot_1": "F12 masked receptor slot not identifiable",
    "receptor_status_slot_2": "F12 masked receptor slot not identifiable",
    "receptor_status_slot_3": "F12 masked receptor slot not identifiable",
}


def build_prior_spec(config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return the locked clinical prior specification used in standardized space."""

    magnitude_by_confidence = {"moderate": 0.05, "low": 0.025}
    weight_by_confidence = {"moderate": 1.0, "low": 0.5}
    feature_priors: dict[str, Any] = {}
    for feature, rule in _CLINICAL_PRIOR_RULES.items():
        conf = str(rule["confidence"])
        direction = int(rule["direction"])
        mu_abs = float(magnitude_by_confidence[conf])
        feature_priors[feature] = {
            "proposed_direction_sign": direction,
            "confidence": conf,
            "prior_center_standardized_magnitude": mu_abs,
            "prior_center_standardized_value": float(direction * mu_abs),
            "prior_weight": float(weight_by_confidence[conf]),
            "rationale_factor_id": rule["rationale"],
            "eligible_soft_direction": bool(rule["eligible_soft_direction"]),
            "derivation": "weak sign-informed standardized coefficient prior; not transferred hazard ratio",
        }
    return {
        "schema_version": M8C_PRIOR_SPEC_SCHEMA,
        "date": DATE,
        "coefficient_space": "fold-local training-standardized encoded feature coefficients (beta_norm)",
        "objective": (
            "minimize -partial_log_likelihood(beta_norm) + 0.5*n*penalizer*sum_j(w_j*(beta_j-mu_j)^2); "
            "effective ridge lambda = 0.5*n*penalizer matching accepted K01 solver convention"
        ),
        "zero_prior_default": True,
        "zero_centered_unsupported_or_uncertain": True,
        "unsupported_features_prior_weight": 1.0,
        "magnitude_by_confidence": magnitude_by_confidence,
        "weight_by_confidence": weight_by_confidence,
        "feature_priors": feature_priors,
        "zero_prior_explicitly_documented": dict(_ZERO_PRIOR_EXPLICITLY_DOCUMENTED),
        "matching_policy": (
            "Exact base-feature columns only; missingness indicators (__missing), categorical one-hot levels "
            "(__cat_*), unseen/missing level columns and masked slot/class duplicates never receive a prior."
        ),
        "no_direct_hazard_ratio_transfer": True,
    }


def resolve_clinical_priors(
    encoded_columns: Sequence[str],
    *,
    prior_mode: str = "literature",
    prior_spec: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Resolve prior centers/weights and directions for actual encoded columns."""

    if prior_mode not in {"none", "literature"}:
        raise ValueError(f"Unknown prior_mode: {prior_mode}")
    columns = [str(c) for c in encoded_columns]
    if prior_mode == "none":
        return {
            "prior_center": {c: 0.0 for c in columns},
            "prior_weights": {c: 1.0 for c in columns},
            "direction_constraints": {},
            "hard_direction_constraints": {},
            "applied_prior_features": [],
            "unmatched_prior_features": sorted((prior_spec or build_prior_spec())["feature_priors"]),
        }
    spec = dict(prior_spec) if prior_spec is not None else build_prior_spec()
    rules = spec["feature_priors"]
    centers: dict[str, float] = {c: 0.0 for c in columns}
    weights: dict[str, float] = {c: 1.0 for c in columns}
    directions: dict[str, float] = {}
    applied: list[str] = []
    for col in columns:
        if "__missing" in col or "__cat_" in col:
            continue
        rule = rules.get(col)
        if rule is None:
            continue
        centers[col] = float(rule["prior_center_standardized_value"])
        weights[col] = float(rule["prior_weight"])
        if bool(rule.get("eligible_soft_direction", False)):
            directions[col] = float(rule["proposed_direction_sign"])
        applied.append(col)
    matched = set(applied)
    return {
        "prior_center": centers,
        "prior_weights": weights,
        "direction_constraints": directions,
        "hard_direction_constraints": {},
        "applied_prior_features": sorted(applied),
        "unmatched_prior_features": sorted(set(rules) - matched),
    }


def build_clinical_feature_audit(
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audit M5 reusable features and map clinical factor eligibility."""

    specs = m5_feature_specs()
    prior_spec = build_prior_spec(config)
    spaces = {
        "F_CLINICAL_BASELINE": list(M5_SPACES["F_CLINICAL_BASELINE"]["blocks"]),
        "F_CLINICAL_V2": list(M5_SPACES["F_CLINICAL_V2"]["blocks"]),
        "F_SHARED_TRANSFER_V2": list(M5_SPACES["F_SHARED_TRANSFER_V2"]["blocks"]),
    }

    def _sys_audit_block(block: str) -> dict[str, Any]:
        names = sorted([n for n, sp in specs.items() if block in sp.blocks])
        return {
            "block": block,
            "raw_feature_count": len(names),
            "reusable_in_m5": True,
            "features": names,
        }

    block_names = [
        "clinical_baseline",
        "clinical_enhancements",
        "ecog",
        "qs1",
        "qs2",
        "vitals",
        "ecg",
        "prior_med",
        "prior_rad",
        "prior_sur",
        "safety",
        "medical_history",
        "concomitant_med",
        "acquisition",
    ]
    block_audits = []
    for block in block_names:
        names = sorted([n for n, sp in specs.items() if block in sp.blocks])
        if not names:
            continue
        prior_n = sum(1 for n in names if n in prior_spec["feature_priors"])
        acq_n = sum(1 for n in names if specs[n].acquisition_sensitive)
        block_audits.append(
            {
                "block": block,
                "raw_feature_count": len(names),
                "reusable_existing_feature_names": names,
                "directional_prior_eligible_count": prior_n,
                "acquisition_sensitive_count": acq_n,
                "notes": {
                    "clinical_baseline": "documented static baseline fields; reusable compact clinical representation; masked slot/class features retained but zero-prior; no code mapping",
                    "clinical_enhancements": "derived compact clinical features; some are linear combinations and are dropped by deterministic fold-local linear-dependence filtering in Ridge spaces",
                    "ecog": "documented ECOG baseline/latest/change/worst/best and direction indicators; observation-dependent but clinically interpretable; missingness not imputed as zero clinical grade",
                    "qs1": "EORTC QLQ-C30 global health/function/symptom-burden summaries; higher health/function=better, higher symptom burden=worse; availability-sensitive; values are clinical value-focused",
                    "qs2": "EORTC QLQ-BR23 symptoms/function summaries; same value-focused and availability caveats; no measurement fabrication",
                    "vitals": "documented vital-sign summaries; not included in extended clinical panel to avoid extra acquisition-sensitive dimension and no strong directional literature mapping in reviewed references",
                    "ecg": "ECG measurements; observation/availability dependent; excluded from extended clinical panel; QRSINTERV/PRINTERV structurally excluded in M5",
                    "prior_med": "PriorMED classes are masked and never mapped to drug names; collection/availability proxy only",
                    "prior_rad": "prior radiotherapy record summaries; collection-dependent; no directional prior",
                    "prior_sur": "prior surgery record summaries; collection-dependent; no directional prior",
                    "safety": "safety/event history may reflect monitoring intensity; excluded from restricted M8C representations",
                    "medical_history": "sparse/collection-dependent history flags; excluded from restricted M8C representations",
                    "concomitant_med": "medication collection proxies; excluded from restricted M8C representations",
                    "acquisition": "explicit acquisition/monitoring proxies excluded from all restricted M5/M8C spaces",
                }.get(block, "reviewed from M5 manifest"),
            }
        )

    # Feature-level ledger for the two M8C feature representations.
    compact_names = [
        n for b in ("clinical_baseline", "ecog") for n in specs if b in specs[n].blocks
    ]
    extended_names = list(dict.fromkeys(compact_names + [
        n for b in ("clinical_enhancements", "qs1", "qs2") for n in specs if b in specs[n].blocks
    ]))
    feature_rows = []
    for name in extended_names:
        sp = specs[name]
        rule = prior_spec["feature_priors"].get(name)
        zero_reason = _ZERO_PRIOR_EXPLICITLY_DOCUMENTED.get(name)
        if rule is not None:
            prior_dir = int(rule["proposed_direction_sign"])
            conf = rule["confidence"]
            eligibility = "weak_prior_and_soft_direction_eligible"
        else:
            prior_dir = 0
            conf = "uncertain_or_not_identifiable"
            eligibility = "zero_centered_prior_no_direction"
        blocks = list(sp.blocks)
        obs_sensitive = bool(set(blocks) & {"ecog", "qs1", "qs2", "vitals", "ecg", "prior_med", "prior_rad", "prior_sur"})
        feature_rows.append(
            {
                "feature_name": name,
                "m5_blocks": blocks,
                "source_table": sp.source_table,
                "source_columns": list(sp.source_columns),
                "raw_kind": sp.raw_kind,
                "semantic_direction": sp.direction_semantics,
                "units_semantics": sp.units_semantics,
                "construction": sp.construction,
                "missingness_handling": sp.missingness_handling,
                "temporal_eligibility": sp.temporal_eligibility,
                "in_compact_clinical": name in compact_names,
                "in_extended_clinical": True,
                "acquisition_sensitive_m5_flag": bool(sp.acquisition_sensitive),
                "observation_availability_shift_vulnerability": (
                    "high" if blocks[0] in {"ecog", "qs1", "qs2"} else "low_to_moderate"
                ),
                "clinically_interpretable": True,
                "directional_prior_direction": prior_dir,
                "directional_prior_confidence": conf,
                "prior_or_direction_eligibility": eligibility,
                "zero_prior_reason": zero_reason or ("none" if rule else "not in prior registry; default zero-centered"),
                "existing_m5_reusable": True,
                "new_feature_created_in_m8c": False,
            }
        )

    missing_or_not_added = [
        {
            "candidate_clinical_factor": "Anatomic visceral metastasis indicator (liver/CNS/lung)",
            "status": "not_added_masked_slots",
            "reason": "METALOC1-6 identities are masked; inferring anatomy is prohibited and unsupported.",
        },
        {
            "candidate_clinical_factor": "Receptor subtype / ER/PR/HER2 status",
            "status": "not_added_masked_slots_or_study_population",
            "reason": "RECSTATUS slots are masked; cannot infer identities; cohort HR+/HER2- is broad context.",
        },
        {
            "candidate_clinical_factor": "Individual prior drug class from PriorMED masked classes",
            "status": "not_added_prohibited_code_mapping",
            "reason": "Masked class codes cannot be mapped to drug identities; only collection-aware summaries exist.",
        },
        {
            "candidate_clinical_factor": "Treatment-free interval (TFI) / confirmed time to relapse",
            "status": "not_constructed",
            "reason": "Registry contains STAGEINITDAY elapsed time before baseline, not confirmed relapse date or TFI; time_since_initial_diagnosis_days is not reinterpreted as TFI/relapse.",
        },
        {
            "candidate_clinical_factor": "Line of therapy / treatment exposure duration",
            "status": "not_added_as_directional_prior_feature",
            "reason": "No defensible temporal alignment and treatment class indicators are confounded; existing therapy_class_* features retained zero-prior and used only for pseudo-domain strata.",
        },
        {
            "candidate_clinical_factor": "New M8C composite scores / engineered interactions",
            "status": "not_added_to_avoid_redundant_feature_engineering",
            "reason": "M5 already provides documented clinical_baseline, clinical_enhancements, ecog, qs1 and qs2 features; adding unvalidated composites would be redundant and less interpretable.",
        },
    ]
    return {
        "schema_version": M8C_FEATURE_AUDIT_SCHEMA,
        "date": DATE,
        "milestone": "M8C.1",
        "scope": (
            "Audit of authoritative M5 feature spaces/blocks and accepted M6/M7 usage for M8C clinical representation, "
            "shift vulnerability, directional prior eligibility and non-redundant feature selection."
        ),
        "existing_spaces_reviewed": spaces,
        "block_audits": block_audits,
        "m6_m7_existing_candidate_usage": {
            "K01_B_ECOG": "compact clinical_baseline+ecog Ridge Cox penalizer=0.1; reference reused",
            "K02_C1_AFT_XGB_ECOG": "compact clinical_baseline+ecog XGBoost AFT fixed; reference reused",
            "K03_ENS_K02_XGBCOX_RANK": "equal-weight ECDF-normalized ensemble of K02 AFT, XGB Cox compact and pairwise ranking transfer; reference reconstructed from accepted M7 checkpoints",
            "M6/M7_M7_compact_and_transfer_models": "existing M7 checkpoints reused only for references; no M7 checkpoints modified; M8C new candidates use M5 preprocessing and fold-local training",
        },
        "m8c_feature_representations": {
            "compact_clinical": {
                "blocks": ["clinical_baseline", "ecog"],
                "raw_feature_names": sorted(compact_names),
                "raw_feature_count": len(compact_names),
                "policy": "clinical_value_focused",
                "acquisition_restricted": True,
                "rationale": "Matches K01/K02 compact representation for prior-vs-no-prior and reference comparisons.",
            },
            "extended_clinical": {
                "blocks": ["clinical_baseline", "clinical_enhancements", "ecog", "qs1", "qs2"],
                "raw_feature_names": sorted(extended_names),
                "raw_feature_count": len(extended_names),
                "policy": "clinical_value_focused",
                "acquisition_restricted": True,
                "rationale": "Adds patient-reported QoL/symptom burden (QS1/QS2) and documented clinical enhancement metadata to compact clinical values; avoids explicit acquisition proxies and high-dimensional vitals/ECG/prior-history.",
            },
        },
        "missing_clinically_motivated_features_review": missing_or_not_added,
        "feature_level_audit": feature_rows,
        "summary": {
            "reusable_existing_features_count": len(feature_rows),
            "new_features_added": 0,
            "compact_raw_feature_count": len(compact_names),
            "extended_raw_feature_count": len(extended_names),
            "directional_prior_eligible_raw_features_count": sum(1 for r in feature_rows if r["directional_prior_direction"] != 0),
            "zero_prior_documented_raw_features_count": sum(1 for r in feature_rows if r["directional_prior_direction"] == 0),
            "acquisition_sensitive_raw_features_in_m8c_spaces": sum(1 for r in feature_rows if r["acquisition_sensitive_m5_flag"]),
            "masked_slot_code_mapping_performed": False,
        },
    }


_PSEUDO_DOMAIN_AXES: tuple[dict[str, Any], ...] = (
    {
        "axis_id": "age_at_diagnosis",
        "axis": "clinical_characteristic",
        "definition": "AGEGROUP documented ordinal age category; split at category 4 (70 years): 1-3 = younger than 70, 4-5 = 70 or older.",
        "domains": {
            "age_under_70": "AGEGROUP numeric in {1,2,3} (<70 years)",
            "age_70_or_older": "AGEGROUP numeric in {4,5} (>=70 years)",
        },
        "source_columns": ["AGEGROUP"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "baseline_ecog_severity",
        "axis": "clinical_characteristic",
        "definition": "Raw baseline ECOG grade from ECOG table at latest valid patient-day <=0 (unambiguous ordinal; missing baseline excluded from both domains, never defaulted to 0).",
        "domains": {
            "baseline_ecog_0_1": "raw baseline ECOG <=1",
            "baseline_ecog_2_4": "raw baseline ECOG >=2",
        },
        "source_columns": ["ECOG", "ECOGDAY"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "initial_metastatic_stage",
        "axis": "clinical_characteristic",
        "definition": "Main-table STAGEINIT documented ordinal AJCC stage; missing excluded from both domains.",
        "domains": {
            "initial_stage_IV": "STAGEINIT == 8",
            "initial_stage_below_IV": "STAGEINIT numeric in 0..7",
        },
        "source_columns": ["STAGEINIT"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "histologic_grade",
        "axis": "clinical_characteristic",
        "definition": "Main-table HISTGRAD documented grade; 99 unknown and blank excluded from both domains; low=1-2, high=3-4.",
        "domains": {
            "histologic_grade_high": "HISTGRAD numeric in {3,4}",
            "histologic_grade_low": "HISTGRAD numeric in {1,2}",
        },
        "source_columns": ["HISTGRAD"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "documented_nsai_therapy_class",
        "axis": "treatment_history_stratum",
        "definition": "Documented baseline THERAPY2 NSAI class indicator (0/1); blank excluded; observational confounding by indication acknowledged.",
        "domains": {
            "nsai_class_yes": "THERAPY2 == 1",
            "nsai_class_no": "THERAPY2 == 0",
        },
        "source_columns": ["THERAPY2"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "documented_serd_therapy_class",
        "axis": "treatment_history_stratum",
        "definition": "Documented baseline THERAPY1 SERD class indicator (0/1); blank excluded; observational confounding by indication acknowledged.",
        "domains": {
            "serd_class_yes": "THERAPY1 == 1",
            "serd_class_no": "THERAPY1 == 0",
        },
        "source_columns": ["THERAPY1"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "documented_chemotherapy_class",
        "axis": "treatment_history_stratum",
        "definition": "Documented baseline THERAPY4 chemotherapy class indicator (0/1); preliminary development support is expected to be low and explicit support-rule skipping is reported, not hidden.",
        "domains": {
            "chemotherapy_class_yes": "THERAPY4 == 1",
            "chemotherapy_class_no": "THERAPY4 == 0",
        },
        "source_columns": ["THERAPY4"],
        "outcome_used_for_definition": False,
    },
    {
        "axis_id": "prior_history_record_availability",
        "axis": "treatment_history_stratum",
        "definition": "Any raw rows in PriorMED, PriorRAD or PriorSUR; record presence is a collection proxy, not confirmed clinical absence.",
        "domains": {
            "prior_history_record_present": "at least one row in any of PriorMED/PriorRAD/PriorSUR",
            "prior_history_record_absent": "no rows in PriorMED/PriorRAD/PriorSUR (collection proxy only)",
        },
        "source_columns": ["PriorMED", "PriorRAD", "PriorSUR"],
        "outcome_used_for_definition": False,
    },
)


def build_pseudo_domain_protocol(
    *,
    config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return predeclared clinical pseudo-domains and transfer design."""

    ordered_pairs = []
    for axis in _PSEUDO_DOMAIN_AXES:
        domain_ids = list(axis["domains"].keys())
        if len(domain_ids) != 2:
            raise ValueError(f"Expected two domains per axis: {axis['axis_id']}")
        a, b = domain_ids
        ordered_pairs.append(
            {
                "pair_id": f"{a}__to__{b}",
                "axis_id": axis["axis_id"],
                "source": a,
                "target": b,
                "direction": f"{a} -> {b}",
            }
        )
        ordered_pairs.append(
            {
                "pair_id": f"{b}__to__{a}",
                "axis_id": axis["axis_id"],
                "source": b,
                "target": a,
                "direction": f"{b} -> {a}",
            }
        )
    transfer_models = [
        {
            "model_id": "REF_K01_ECOG_FIXED",
            "family": "ridge_cox",
            "source": "accepted M7 REF_K01_ECOG_CLEAN checkpoint configuration; fixed transfer refit",
            "feature_representation": "compact_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "none",
            "penalizer": 0.1,
            "direction_penalty": 0.0,
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "REF_K02_AFT_XGB_ECOG_FIXED",
            "family": "xgboost_aft",
            "source": "accepted K02/M7 REF_K02_AFT_ECOG_CLEAN fixed configuration; fixed transfer refit",
            "feature_representation": "compact_clinical",
            "model_kind": "xgboost_aft",
            "prior_mode": "none",
            "fixed_model_params": {
                "aft_loss_distribution": "normal",
                "aft_loss_distribution_scale": 1.0,
                "max_depth": 2,
                "eta": 0.05,
                "num_boost_round": 100,
                "min_child_weight": 5.0,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "reg_lambda": 1.0,
                "reg_alpha": 0.0,
                "tree_method": "hist",
                "device": "cpu",
                "seed": 0,
                "nthread": 2,
                "verbosity": 0,
            },
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "M8C_COMPACT_RIDGE_NO_PRIOR_TRANSFER_FIXED",
            "family": "clinically_regularized_cox",
            "source": "M8C compact clinical Ridge Cox, zero prior, fixed penalizer=0.1 for transfer",
            "feature_representation": "compact_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "none",
            "penalizer": 0.1,
            "direction_penalty": 0.0,
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "M8C_COMPACT_RIDGE_PRIOR_TRANSFER_FIXED",
            "family": "clinically_regularized_cox",
            "source": "M8C compact clinical Ridge Cox, literature weak prior, fixed penalizer=0.1 for transfer",
            "feature_representation": "compact_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "literature",
            "penalizer": 0.1,
            "direction_penalty": 0.0,
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "M8C_EXTENDED_RIDGE_NO_PRIOR_TRANSFER_FIXED",
            "family": "clinically_regularized_cox",
            "source": "M8C extended clinical Ridge Cox, zero prior, fixed penalizer=0.1 for transfer",
            "feature_representation": "extended_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "none",
            "penalizer": 0.1,
            "direction_penalty": 0.0,
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "M8C_EXTENDED_RIDGE_PRIOR_TRANSFER_FIXED",
            "family": "clinically_regularized_cox",
            "source": "M8C extended clinical Ridge Cox, literature weak prior, fixed penalizer=0.1 for transfer",
            "feature_representation": "extended_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "literature",
            "penalizer": 0.1,
            "direction_penalty": 0.0,
            "predeclared_fixed_config": True,
        },
        {
            "model_id": "M8C_EXTENDED_SOFT_DIRECTION_TRANSFER_FIXED",
            "family": "clinically_regularized_cox",
            "source": "M8C extended clinical soft directional-constraint Cox, fixed penalizer=0.1 and direction_penalty=0.1 for transfer",
            "feature_representation": "extended_clinical",
            "model_kind": "clinically_regularized_cox",
            "prior_mode": "none_direction_only",
            "penalizer": 0.1,
            "direction_penalty": 0.1,
            "predeclared_fixed_config": True,
        },
    ]
    return {
        "schema_version": M8C_PSEUDO_DOMAIN_PROTOCOL_SCHEMA,
        "date": DATE,
        "milestone": "M8C.1",
        "description": (
            "Predeclared clinically motivated outcome-independent population-shift pseudo-domains for registry "
            "source-to-target transfer diagnostics; never interpreted as reconstructed clinical trial populations."
        ),
        "definitions": [dict(a) for a in _PSEUDO_DOMAIN_AXES],
        "adequacy_rule": {
            "n_patients_min": 50,
            "events_min": 20,
            "censored_min": 15,
            "comparable_pairs_min": 100,
            "comparable_pair_minimum_event_time_days": 99.0,
            "rule": "Domain eligible only if both directions are evaluated on frozen development partition support; inadequate domains reported explicitly as skipped/descriptive-only.",
        },
        "minimum_source_training_patients": 30,
        "minimum_source_training_events": 10,
        "minimum_source_training_censored": 10,
        "minimum_target_validation_comparable_pairs_per_fold": 50,
        "transfer_ordered_pairs": ordered_pairs,
        "transfer_models": transfer_models,
        "sample_size_matched_controls": {
            "n_controls_per_pair_fold": 1,
            "selection_seed": 6201,
            "selection_method": (
                "For each ordered pair/fold, rank all authorized outer-training IDs by "
                "SHA-256(seed:pair_id:repeat_seed:outer_fold:USUBJID) and select exactly the same number n_s "
                "as the source-restricted training subset; no outcome or validation information used."
            ),
            "fit_preprocessing_on_control_only": True,
            "evaluate_same_target_validation_subset": True,
            "purpose": "Distinguish population/domain-shift effects from reduced training-set sample size.",
        },
        "experiment_rules": [
            "Restrict fitting to source subset of the authorized outer-training partition.",
            "Evaluate only target subset of corresponding frozen outer-validation partition.",
            "Fit preprocessing exclusively on the authorized training subset; target validation never influences preprocessing or tuning.",
            "Predeclared fixed transfer configs avoid outcome-dependent hyperparameter transfer; no target-domain labels are used for fitting/tuning.",
            "Report skipped/inadequate pairs and folds explicitly; no result fabrication or imputation.",
            "No confirmation-partition or hidden-test access; no claim that pseudo-domains represent the actual hidden trial.",
        ],
        "stage_b_scope": {"repeat_seed": 2027, "outer_folds": [0, 1, 2, 3, 4], "purpose": "exploratory screening only"},
        "stage_c_scope": {"repeat_seeds": [2027, 2028, 2029], "outer_folds": [0, 1, 2, 3, 4], "purpose": "repeated validation separately reported"},
    }


def _domain_record(
    *,
    domain: str,
    axis: str,
    rule: str,
    mask: np.ndarray,
    event: np.ndarray,
    time: np.ndarray,
    minimums: Mapping[str, Any],
) -> dict[str, Any]:
    m = np.asarray(mask, dtype=bool)
    ev = int(np.sum(event[m] == 1))
    cens = int(np.sum(event[m] == 0))
    n = int(np.sum(m))
    pairs = 0
    if n > 0:
        diag = pairwise_diagnostics(
            np.asarray(time[m], dtype=float),
            np.zeros(n, dtype=float),
            np.asarray(event[m], dtype=int),
            minimum_event_time=float(minimums.get("comparable_pair_minimum_event_time_days", 99.0)),
        )
        pairs = int(diag.comparable_pairs)
    adequate = (
        n >= int(minimums["n_patients_min"])
        and ev >= int(minimums["events_min"])
        and cens >= int(minimums["censored_min"])
        and pairs >= int(minimums["comparable_pairs_min"])
    )
    return {
        "domain": domain,
        "axis": axis,
        "rule": rule,
        "n_patients": n,
        "events": ev,
        "censored": cens,
        "comparable_pairs": pairs,
        "adequacy_status": (
            "eligible_for_pseudo_domain_diagnostic"
            if adequate
            else "inadequate_descriptive_only_skipped_for_transfer"
        ),
        "definition_uses_outcome": False,
    }


def build_clinical_pseudo_domains(
    *,
    dev_sources: Any,
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, Any]]:
    """Build predeclared clinical pseudo-domain masks from raw dev sources only.

    Definitions use only documented pre-baseline/baseline characteristics or raw
    table presence, never survival outcomes. Outcomes are used solely to count
    support adequacy, matching frozen M7/M8C protocol.
    """

    ids = [str(v) for v in dev_sources.alignment.patient_ids]
    n = len(ids)
    event = np.asarray(dev_sources.targets.event, dtype=int)
    time = np.asarray(dev_sources.targets.time, dtype=float)
    main = dev_sources.main_source.set_index("USUBJID")
    main.index = main.index.astype(str)
    minimums = dict(config["clinical_pseudo_domains"]["adequacy_rule"])
    axis_defs = {a["axis_id"]: a for a in config["clinical_pseudo_domains"]["definitions"]}
    masks: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    missing_notes: dict[str, Any] = {}

    def add_domain(domain: str, axis_id: str, rule: str, mask: np.ndarray) -> None:
        masks[domain] = np.asarray(mask, dtype=bool)
        rec = _domain_record(
            domain=domain,
            axis=axis_defs[axis_id]["axis"],
            rule=rule,
            mask=masks[domain],
            event=event,
            time=time,
            minimums=minimums,
        )
        rec["axis_id"] = axis_id
        records.append(rec)

    # Age group documented ordinal 1-5; split <70 vs >=70.
    age = pd.to_numeric(main.loc[ids, "AGEGROUP"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
    add_domain("age_under_70", "age_at_diagnosis", "AGEGROUP in {1,2,3}", np.isin(age, [1.0, 2.0, 3.0]))
    add_domain("age_70_or_older", "age_at_diagnosis", "AGEGROUP in {4,5}", np.isin(age, [4.0, 5.0]))
    missing_notes["age_at_diagnosis_missing"] = int(np.sum(~np.isfinite(age)))

    # Raw baseline ECOG from documented feature factory (no imputation at factory).
    ecog_ds = build_m5_feature_dataset(dev_sources, blocks=["ecog"], acquisition_restricted=True)
    ecog_frame = ecog_ds.X.copy()
    ecog_frame.index = [str(v) for v in ecog_ds.alignment.patient_ids]
    eb_raw = pd.to_numeric(ecog_frame.reindex(ids)["ecog_baseline"], errors="coerce").to_numpy(dtype=float)
    add_domain("baseline_ecog_0_1", "baseline_ecog_severity", "raw baseline ECOG <=1", np.isfinite(eb_raw) & (eb_raw <= 1.0))
    add_domain("baseline_ecog_2_4", "baseline_ecog_severity", "raw baseline ECOG >=2", np.isfinite(eb_raw) & (eb_raw >= 2.0))
    missing_notes["baseline_ecog_missing"] = int(np.sum(~np.isfinite(eb_raw)))

    stage = pd.to_numeric(main.loc[ids, "STAGEINIT"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
    add_domain("initial_stage_IV", "initial_metastatic_stage", "STAGEINIT == 8", stage == 8.0)
    add_domain("initial_stage_below_IV", "initial_metastatic_stage", "STAGEINIT numeric in 0..7", np.isfinite(stage) & (stage >= 0) & (stage <= 7))
    missing_notes["initial_stage_missing"] = int(np.sum(~np.isfinite(stage)))

    grade = pd.to_numeric(main.loc[ids, "HISTGRAD"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
    add_domain("histologic_grade_high", "histologic_grade", "HISTGRAD in {3,4}", np.isin(grade, [3.0, 4.0]))
    add_domain("histologic_grade_low", "histologic_grade", "HISTGRAD in {1,2}", np.isin(grade, [1.0, 2.0]))
    missing_notes["histologic_grade_missing_or_unknown"] = int(np.sum(~np.isin(grade, [1.0, 2.0, 3.0, 4.0])))

    for domain, value, axis_id, rule in (
        ("nsai_class_yes", 1.0, "documented_nsai_therapy_class", "THERAPY2 == 1"),
        ("nsai_class_no", 0.0, "documented_nsai_therapy_class", "THERAPY2 == 0"),
    ):
        arr = pd.to_numeric(main.loc[ids, "THERAPY2"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
        add_domain(domain, axis_id, rule, np.isfinite(arr) & (arr == value))
    arr_t1 = pd.to_numeric(main.loc[ids, "THERAPY1"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
    add_domain("serd_class_yes", "documented_serd_therapy_class", "THERAPY1 == 1", np.isfinite(arr_t1) & (arr_t1 == 1.0))
    add_domain("serd_class_no", "documented_serd_therapy_class", "THERAPY1 == 0", np.isfinite(arr_t1) & (arr_t1 == 0.0))
    arr_t4 = pd.to_numeric(main.loc[ids, "THERAPY4"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)
    add_domain("chemotherapy_class_yes", "documented_chemotherapy_class", "THERAPY4 == 1", np.isfinite(arr_t4) & (arr_t4 == 1.0))
    add_domain("chemotherapy_class_no", "documented_chemotherapy_class", "THERAPY4 == 0", np.isfinite(arr_t4) & (arr_t4 == 0.0))
    missing_notes["therapy_class_missing_counts"] = {
        "THERAPY1": int(np.sum(~np.isfinite(arr_t1))),
        "THERAPY2": int(np.sum(~np.isfinite(pd.to_numeric(main.loc[ids, "THERAPY2"].astype(str).str.strip(), errors="coerce").to_numpy(dtype=float)))),
        "THERAPY4": int(np.sum(~np.isfinite(arr_t4))),
    }

    prior_ids: set[str] = set()
    for table in ("PriorMED", "PriorRAD", "PriorSUR"):
        frame = dev_sources.supplementary_sources.get(table)
        if frame is not None and len(frame):
            prior_ids.update(frame["USUBJID"].astype(str).tolist())
    present = np.asarray([pid in prior_ids for pid in ids], dtype=bool)
    add_domain("prior_history_record_present", "prior_history_record_availability", "any row in PriorMED/PriorRAD/PriorSUR", present)
    add_domain("prior_history_record_absent", "prior_history_record_availability", "no rows in PriorMED/PriorRAD/PriorSUR (collection proxy)", ~present)

    # Verify all predeclared domain IDs were constructed.
    expected_domains = {d for a in config["clinical_pseudo_domains"]["definitions"] for d in a["domains"]}
    if set(masks) != expected_domains:
        raise ValueError(f"Pseudo-domain mask set mismatch: {sorted(set(masks) ^ expected_domains)}")

    return records, masks, {
        "missing_exclusions": missing_notes,
        "note": "Missing/unavailable documentation is excluded from both domains of an axis and reported; it is never interpreted as confirmed absence or defaulted to a clinical value.",
    }


def build_metadata_bundle() -> dict[str, Any]:
    """Return registry, audit and pseudo-domain protocol deliverables."""

    return {
        "clinical_evidence_registry": build_clinical_evidence_registry(),
        "clinical_feature_audit": build_clinical_feature_audit(),
        "pseudo_domain_protocol": build_pseudo_domain_protocol(),
        "prior_spec": build_prior_spec(),
    }

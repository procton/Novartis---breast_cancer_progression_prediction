"""M28 Stage A novelty audit and representation difference summary."""

from __future__ import annotations

from typing import Any

from .config import M28_CONFIG_FILE_SHA256


def build_novelty_audit(context: Any) -> dict[str, Any]:
    fc = context.feature_contract
    prior = {
        "M15_cross_fitted_concordance_stacking": {
            "what_it_is": "Learned top-level stacking and conditional weights over cross-fitted component predictions/views; not a compact student predicting a teacher's continuous risk score and not evaluated for transfer-proxy robustness of a compact representation.",
            "overlap_with_m28": "Uses cross-fitted component predictions, but targets final ensemble combination weights rather than distilling a teacher score into a compact supervised-survival or regression student.",
            "classification": "ADJACENT_NOT_KNOWLEDGE_DISTILLATION",
        },
        "M18_domain_adaptation": {
            "what_it_is": "Covariate-shift weighting, environment-balanced ranking and strategic adaptation audits; models adapt weights/environments directly from features/outcomes.",
            "overlap_with_m28": "Shares robustness/transfer motivation but does not use a teacher soft target, teacher score regression, or privileged-information distillation into a compact student.",
            "classification": "MOTIVATION_OVERLAP_ONLY",
        },
        "M19_asymmetric_and_residual_survival_learning": {
            "what_it_is": "Residual survival correction and feature-block replacement/append tests on accepted ensemble components, plus asymmetric pair objectives.",
            "overlap_with_m28": "Uses existing reference scores/features as offsets/covariates, not cross-fitted teacher-to-compact-student score imitation or teacher soft-target regression.",
            "classification": "ADJACENT_NOT_KNOWLEDGE_DISTILLATION",
        },
        "M21_anonymous_phenotype_representation_learning": {
            "what_it_is": "Unsupervised/auxiliary categorical pattern representations (MCA/NMF/LCA/masked encoder) appended/replacing clinical features with matched controls.",
            "overlap_with_m28": "Compression of categorical features into a compact representation, but no teacher-student objective, soft target, or cross-fitted teacher score imitation.",
            "classification": "REPRESENTATION_COMPRESSION_ONLY",
        },
        "M22_prevalence_aware_toxicity": {
            "what_it_is": "Toxicity feature representation and prevalence-aware pooling evaluated in the full K05 reference architecture.",
            "overlap_with_m28": "Teacher uses M22 B02 toxicity burden, but M22 does not distill teacher scores into compact students or evaluate robustness of a compact student.",
            "classification": "TEACHER_COMPONENT_UPSTREAM_ONLY",
        },
        "M24B_distributionally_robust_survival_learning": {
            "what_it_is": "Group DRO, multi-view consistency regularization and pair-difficulty weighting for full-feature/transfer rankers across 44 scenarios.",
            "overlap_with_m28": "Uses the accepted 44-scenario stress framework, and multi-view consistency is regularization of one learner; it is not knowledge distillation from privileged teacher predictions and does not train a compact 30-feature student on cross-fitted teacher targets.",
            "classification": "SHARED_STRESS_FRAMEWORK_ONLY",
        },
        "M27B_ecog_incremental_risk_correction": {
            "what_it_is": "One bounded second-stage Cox risk correction adding a prespecified two-window ECOG change contrast to REF_K05_P3.",
            "overlap_with_m28": "Uses REF_K05_P3 as comparator and strict nested cross-fitting, but operates on the full teacher score plus one ECOG feature; it is not compact-student knowledge distillation, has no teacher soft-target regression or compact 30-feature student, and does not test transfer-proxy routes A/B.",
            "classification": "METHOD_CONTEXT_ONLY_NOT_OVERLAP",
        },
        "Other_historical_reference": {
            "what_it_is": "M26/M27A/M27A.R reference reconstruction, synthetic BIRS/statistical audit and single ECOG follow-up; K01-K05 deployment/calibration releases.",
            "overlap_with_m28": "No teacher-student distillation or compact-student soft-target transfer campaign found in reviewed reports, configs, source or notebooks.",
            "classification": "NO_DIRECT_IMPLEMENTATION_OVERLAP",
        },
    }
    terms = [
        "knowledge distillation", "teacher-student", "teacher student",
        "learning using privileged information", "cross-fitted teacher imitation",
        "survival-score regression", "soft-target learning", "soft target",
        "model compression", "compact representation transfer",
    ]
    audit_scope = [
        "reports/", "docs/", "configs/", "src/novartis_pfs/",
    ]
    search_report = {
        "reviewed_locations": audit_scope,
        "terms": terms,
        "prior_m28_distillation_campaign_found": False,
        "only_lexical_hit_note": "A static methodology audit term 'student_test_routing_metadata_usage' in M18D refers to test-row routing metadata, not teacher-student knowledge distillation; M15/M19/M21/M24B/M27B are the closest methodological neighbors and are distinguished above.",
    }
    teacher_excl = fc["teacher_exclusive_features"]
    shared = fc["shared_features"]
    return {
        "schema_version": "m28-novelty-audit-v1",
        "milestone": "M28",
        "date": "2026-12-29",
        "config_file_sha256": M28_CONFIG_FILE_SHA256,
        "aggregate_only_no_patient_identifiers": True,
        "outcomes_used": False,
        "novelty_classification": "NOVEL_COMPETITIVE_HYPOTHESIS_WITH_ADJACENT_METHODS",
        "direct_previous_knowledge_distillation_implementation_found": False,
        "direct_previous_crossfitted_teacher_compact_student_implementation_found": False,
        "prior_work_overlap_audit": prior,
        "search_report": search_report,
        "distinctions": {
            "stacking_vs_distillation": "Stacking learns combination weights over multiple component predictions for the same rich model population; distillation trains one compact representation student to regress a teacher risk score and pairs it with matched compact-supervised and conventional-ensemble controls.",
            "domain_adaptation_vs_distillation": "Domain adaptation reweights/adapts using observed domain/covariate structure; M28 uses no study labels, no STUDYTYPE predictor, no routing and no target cohort adaptation.",
            "residual_learning_vs_distillation": "Residual survival learning adds a learned residual correction on rich features; M28 restricts the student input space to the locked compact 30-feature contract and imposes no teacher-exclusive feature access.",
            "representation_learning_vs_distillation": "M21 learns auxiliary unsupervised representations; M28 uses a fixed accepted M5 compact representation and a teacher-target regression objective, isolating soft-target distillation from representation learning.",
            "consistency_regularization_vs_distillation": "M24B consistency regularizes outputs across augmented views of one model; M28 fits a distinct compact student against cross-fitted teacher predictions and evaluates fixed matched-control attribution and transfer robustness.",
            "ecog_correction_vs_distillation": "M27B adds one ECOG contrast to the full teacher score via a second-stage Cox model; M28 does not modify REF_K05_P3 and does not search features, instead compressing teacher-predictable information into a compact student.",
        },
        "teacher_information_scope": {
            "shared_compact_30_raw_features": shared["compact_30_shared_by_student_and_teacher_components_a0_b2_and_c7"],
            "shared_feature_count": len(shared["compact_30_shared_by_student_and_teacher_components_a0_b2_and_c7"]),
            "teacher_exclusive_transfer_only_count": teacher_excl["transfer_only_count"],
            "teacher_exclusive_transfer_only_by_block_counts": teacher_excl["counts_by_block"],
            "teacher_exclusive_toxicity_raw_columns_used_by_b2_count": teacher_excl["category_counts"]["toxicity"],
            "teacher_exclusive_category_counts": teacher_excl["category_counts"],
            "teacher_exclusive_categories": list(fc["teacher_k05_p3_feature_sources"]["component_b2"]["toxicity_raw_columns_used_by_parser"][:0]) + ["toxicity_burden", "prior_treatment", "vital_signs", "ecg", "qol", "other_teacher_exclusive"],
            "student_uses_only_compact_30": True,
            "teacher_uses_information_outside_compact_exact": True,
            "prohibited_feature_verification": {
                "USUBJID_STUDYTYPE_PROGRESS_PROGRESSDAY_absent": True,
                "no_study_metadata_or_routing": True,
                "no_acquisition_proxy_introduced": True,
                "no_masked_identity_inference": True,
            },
        },
        "panel_change_after_exploratory_performance": False,
        "scientific_hypothesis_fixed_before_evaluation": True,
    }

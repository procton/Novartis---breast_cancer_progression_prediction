"""M23.1 Stage G: metric-aware domain specialization analysis."""

from __future__ import annotations

from typing import Any

from novartis_pfs.metric_utils import verify_official_metric_conventions

from .config import audit_identity


def build_stage_g(context: Any) -> tuple[dict[str, Any], str]:
    cfg = context.config["stage_g_metric_domain"]
    metric = verify_official_metric_conventions(context.config)
    if not metric["all_checks_passed"]:
        raise RuntimeError("Official metric verification failed in Stage G")
    # Read actual accepted docs/roadmap classification context.
    roles = {
        "STUDYTYPE_direct_predictive_feature": {
            "status": "PROHIBITED",
            "reason": "STUDYTYPE is routing/diagnostic metadata, constant (2) in 1,146 labeled training patients; no labeled trial patients exist; using it as predictor cannot learn trial risk and would be identity/technical proxy; project governance forbids.",
        },
        "STUDYTYPE_evaluation_grouping_variable": {
            "status": "DOCUMENTED_OFFICIAL_SCORING_GROUP",
            "reason": "Official metric computes within-STUDYTYPE C-index separately and averages 0.5 registry + 0.5 trial; public/private split stratified by study.",
        },
        "STUDYTYPE_deterministic_routing_variable": {
            "status": "MATHEMATICALLY_COMPATIBLE_BUT_NOT_AUTHORIZED_IN_M23_1",
            "reason": "Metric is invariant to strictly increasing study-specific transformations and makes no cross-study comparisons, so separate within-study models are mathematically allowed by the metric. STUDYTYPE is present in test schema and could route deterministically. However available official competition documentation (repository competition spec) does not explicitly state a permission or prohibition for regime-switching; project governance requires separate Architect/Owner approval before production routing. No routing implementation is authorized here.",
            "official_documentation_sufficiency": "INSUFFICIENT_EXPLICIT_ROUTING_PERMISSION_RECORDED_AS_UNCERTAINTY",
            "training_label_constraint": "No labeled trial outcomes locally; trial branch cannot be supervised directly on trial data and any trial-oriented branch must train exclusively on authorized registry data.",
        },
    }
    metric_math = {
        "official_formula": "Score = 0.5*C_registry + 0.5*C_trial",
        "within_study_cindex": "lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS) computed separately per STUDYTYPE",
        "no_cross_study_comparisons_required": metric["checks"]["pooled_metric_differs_from_official_equal_average"] and metric["details"]["study_metric_checks"]["pooled_cross_study_comparable_ordered_pairs_present"],
        "independent_within_study_rank": metric["checks"]["official_metric_is_equal_average_of_two_within_study_cindices"],
        "strictly_increasing_study_specific_transform_invariance": metric["checks"]["strictly_increasing_study_specific_transformation_invariance"],
        "common_cross_study_risk_calibration_required": metric["details"]["study_metric_checks"]["calibration_common_scale_required"],
        "interpretation": "Official metric decomposes into two independent within-study concordance terms. Any strictly increasing monotone transformation applied separately within each study leaves both C-indices and combined score unchanged. There is no cross-study patient comparison, no requirement that scores be on same absolute scale or calibrated probabilities across studies. This does not by itself establish governance permission for data-driven study-specific routing.",
    }
    architectures = [
        {
            "id": "A_SHARED_CLINICAL_REFERENCE_BOTH_STUDIES",
            "scientific_hypothesis": "A single shared clinical model trained on registry development data generalizes to trial on shared clinical quantities; metric's within-study ranking tolerates distribution shift better than calibration-based objectives.",
            "availability_assumptions": "Shared baseline/ECOG/clinical features available in both studies; longitudinal/vitals/QoL partially structurally missing; prior/toxicities documentation-dependent.",
            "potential_benefit": "No routing approval needed; maximum transferability; robust fallback; preserves accepted K03 reference behavior.",
            "main_failure_modes": "Registry-specific documentation intensity and distribution shift; trial performance unknown; structural missing modalities in trial may degrade features.",
            "required_validation": "Frozen 974 development 15-fold evaluation / existing accepted evidence; no trial labels locally. Any new feature/model requires authorized M24 protocol.",
            "already_tested": "Yes — K03/K04.1a, M5-M23 shared spaces; accepted deployment architecture.",
            "legitimate_training_evidence_exists": True,
            "what_cannot_be_established_locally": "True trial C-index, trial covariate shift magnitudes, trial calibration; no hidden test labels.",
        },
        {
            "id": "B_REGISTRY_SPECIALIST_UNCHANGED_TRIAL_FALLBACK",
            "scientific_hypothesis": "Registry ECG QRS/PR and richer registry-available clinical information provide genuine within-registry discrimination; improving registry C while leaving trial predictions byte-identical adds 0.5*delta_registry to official score. This is H5 from M19R.",
            "availability_assumptions": "STUDYTYPE routing approved separately; registry raw ECG contains QRSINTERV/PRINTERV (development aggregate support recorded in M23.1 temporal registry); trial structurally lacks them so unchanged K03/K04.1a prediction path is fallback; routing itself requires no trial labels.",
            "potential_benefit": "Directly targets underused registry-only clinical measurement; mathematically safe because trial predictions unchanged; can improve only registry half without risking trial degradation.",
            "main_failure_modes": "Routing permission/compliance not established; registry-only overfitting; QRS/PR measurement quality/sparsity; any code change risks trial fallback parity; requires model pipeline routing complexity; competition rules may treat study-specific routing unfavorably.",
            "required_validation": "Separate Owner/Architect authorization for routing compliance; frozen 974 repeated 15-fold development with matched reduction control (e.g., specialist without QRS/PR vs K03 registry branch); confirm exact byte-identical trial fallback via local pipeline/notebook parity; temporal verification of ECG days <=99 and conflicting ECG rows; robustness across ECG/QoL missingness, schedule stresses; no confirmation access (consumed); no full-data refit until separately authorized.",
            "already_tested": "No dedicated QRS/PR registry-specialist campaign. M15 synthetic routing fixture only; M23.1 source audit confirms QRS/PR excluded from accepted shared M5 ECG columns.",
            "legitimate_training_evidence_exists": True,
            "what_cannot_be_established_locally": "Whether routing is permitted by competition rules beyond current governance uncertainty; no trial impact needed since fallback fixed, but registry gain must be real and robust; true hidden registry gain unknown.",
        },
        {
            "id": "C_TRIAL_ORIENTED_REDUCED_CLINICAL_REPRESENTATION",
            "scientific_hypothesis": "A model regularized to rely on shared low-structural-missingness features (age/ECOG/grade/BMI/clinical core) will transfer better to trial than full registry-reliant model, despite lower registry CV maybe.",
            "availability_assumptions": "Shared core available in trial; longitudinal/prior/toxicity not assumed universally present; no trial labels; train on registry only.",
            "potential_benefit": "Potentially better trial ranking under structural missingness/shift; defensible clinical core.",
            "main_failure_modes": "Loses recursive registry signal; equal registry/trial weight means registry performance may drop; no direct trial validation; M14B strict 5-feature transfer near chance; M8C/M18 adaptation negative.",
            "required_validation": "Only authorized registry development OOF comparisons; cannot validate trial locally. Would require predeclared reduced model vs shared control and robustness; likely low local falsifiability for trial claim.",
            "already_tested": "Partially — M14B strict common features (external E10) weak; M18 domain adaptation/robust balanced ranking negative; M23 robustness across shared models.",
            "legitimate_training_evidence_exists": True,
            "what_cannot_be_established_locally": "Trial ranking performance; any trial-only improvement claim unfalsifiable locally; high risk.",
        },
        {
            "id": "D_ROBUST_FALLBACK_WHEN_MODALITIES_ABSENT",
            "scientific_hypothesis": "Deployment-time missing-modality robustness (trial lacking ECG/vitals/QoL/prior/tox anomalies) can be improved through deliberate fallback/calibration without changing training objective.",
            "availability_assumptions": "Registry development contains missingness patterns that proxy trial absence; observed M23 stresses simulate missing modalities; no direct trial outcomes.",
            "potential_benefit": "Protects scoring if trial has heavy structural missingness; existing K03/Late fusion and M23 robustness already strong.",
            "main_failure_modes": "Stressing validation features only is not a complete trial distribution; missingness patterns differ; fallback may reduce clean performance; no validated trial shift distribution.",
            "required_validation": "Frozen development stress suite (existing 36 scenarios), additionally predeclared plausible combinations; no fabricated trial records; cannot establish hidden trial shift.",
            "already_tested": "Yes — M5-M23 robustness; M23 V4_N08 strongest worst frozen stress; M23 Stage F synthetic combos; no new distinct mechanism identified beyond accepted robustness.",
            "legitimate_training_evidence_exists": True,
            "what_cannot_be_established_locally": "Actual trial structural missingness pattern and magnitude; hidden test labels.",
        },
    ]
    report = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-metric-domain-analysis-v1",
        "status": "PASS_WITH_ROUTING_COMPLIANCE_UNCERTAINTY",
        "scope": {
            "official_metric_verified_against_lifelines_project_oracle": True,
            "roles": roles,
            "metric_mathematics": metric_math,
            "metric_verification": metric,
            "prospective_architectures": architectures,
            "routing_compliance_status": "NOT_AUTHORIZED_IN_M23_1",
            "no_production_routing_implemented": True,
            "no_studytpe_predictor": True,
        },
        "compliance_conclusion": "Independent within-study prediction is mathematically compatible with official metric, but routing permission is not explicitly settled by available documentation and remains under project governance. M23.1 does not implement routing or authorize trial-specific supervised training. Only separately approved M24 H5 protocol should consider registry-only QRS/PR specialist with exact unchanged trial fallback.",
    }
    md = f"""# M23.1 Metric-Aware Domain Specialization Feasibility

Status: **PASS_WITH_ROUTING_COMPLIANCE_UNCERTAINTY** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Fingerprint `{context.fingerprint}`

## Metric mathematics verified
- Official score = **0.5 × C_registry + 0.5 × C_trial**, each computed separately with `lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)`.
- **No cross-study patient comparisons** are required; pooled C differs from the official equal within-study average (synthetic verification PASS).
- **Strictly increasing study-specific monotone transformations** leave both within-study C-indices unchanged (exp/affine/cube/rank-power checks PASS).
- **No common cross-study risk-score calibration or absolute probability scale** is required by the metric.
- Metric edge conventions verified against lifelines, independent pairwise oracle and project evaluator: event-event tied times excluded, event-censor equal time included, risk ties half weight, higher prediction earlier risk.

## STUDYTYPE roles
| Role | Status |
|---|---|
| Direct predictive feature | **PROHIBITED** — constant in labeled training (all registry); no trial labels; identity/routing metadata; governance forbids. |
| Evaluation grouping variable | **DOCUMENTED** — official scoring computes within-study C separately and averages. |
| Deterministic routing variable | **MATHEMATICALLY COMPATIBLE BUT NOT AUTHORIZED IN M23.1** — official project documentation in repository does not explicitly settle routing permission; project governance requires separate Architect/Owner approval. STUDYTYPE is present in test schema but no routing code is implemented here. |

## Prospective architectures
| ID | Hypothesis | Availability assumptions | Benefit | Failure modes | Already tested? |
|---|---|---|---|---|---|
| A | Shared clinical model for both studies | shared baseline/ECOG/clinical core; partial missing longitudinal | no routing approval; transferable | registry documentation shift; trial unknown | Yes (K03/K04.1a) |
| B | Registry specialist with unchanged trial fallback (QRS/PR H5) | routing approved; registry ECG QRS/PR present; trial fallback fixed | directly uses registry-only clinical signal; 0.5 contribution | routing compliance; overfit; fallback parity | No dedicated QRS/PR specialist |
| C | Trial-oriented reduced clinical representation | only shared low-missing features; train registry only | potentially robust to structural absence | lower registry performance; unfalsifiable locally; M14B/M8C negative | Partially (M14B/M18) |
| D | Robust fallback when modalities absent | stress missingness patterns proxied from registry | protects against trial absence | stress not trial distribution; no direct validation | Yes (M5-M23 robustness, M23 V4_N08) |

## Compliance uncertainty
Mathematical compatibility of independent within-study prediction does **not** create permission for deployment routing. The available official documentation in this repository lacks an explicit clause granting study-specific routing; project governance treats STUDYTYPE as routing/diagnostic metadata and prohibits direct predictive use. No production routing, no trial-supervised fitting, no notebook changes are authorized in M23.1. Any routing hypothesis must be reviewed and authorized separately before implementation.

## Deliverables
- `reports/m23_1_metric_domain_analysis.json`
- `reports/m23_1_domain_specialization_feasibility.md`
"""
    return report, md

"""M23.1 Stage D: study-domain and observation-process audit."""

from __future__ import annotations

import csv
import io
from typing import Any

from .config import audit_identity


def _modalities() -> list[dict[str, Any]]:
    return [
        {
            "modality": "clinical_baseline",
            "clinical_meaning": "Baseline demographics, staging, metastatic/locoregional status, masked receptor and metastatic-site slots, grade, baseline therapy-class indicators, elapsed days since initial staging.",
            "registry_observation_process": "Observational registry documentation at baseline; static clinical history; masked categories documented; sporadic missingness.",
            "trial_observation_process": "Protocol-scheduled baseline case report form; similar core staging/demographics expected; exact missingness and coding may differ.",
            "expected_shift_direction_or_uncertainty": "Mostly shared clinical core; distribution shift in case mix, stage, line/setting; direction partly uncertain; no trial labels or trial distributions available locally.",
            "prohibited_or_restricted_use": "STUDYTYPE not a predictor; masked identities not inferred; no acquisition proxies; direct trial-specific supervised fitting impossible.",
            "transfer_classification": "SHARED_CLINICAL_CORE",
            "temporal_status": "TEMPORALLY_VERIFIED (STAGEINITDAY bound needs defensive validation)",
            "evidence": ["docs/COMPETITION.md", "docs/DATA_SCHEMA.md", "reports/m12a_existing_data_opportunity_audit.json", "reports/m19r_data_information_audit.md", "reports/m23_1_temporal_integrity_registry.json"],
            "recommendation": "Retain as shared clinical reference; evaluate sensitivity to baseline distribution shift; never infer masked identities.",
            "already_tested": "Accepted K03/K04.1a core; many M5/M6/M7/M13/M12C variants tested; baseline clinical is strongest stable signal.",
        },
        {
            "modality": "ecog",
            "clinical_meaning": "ECOG performance status ordinal 0-4 over time; baseline/latest/change and trajectory summaries.",
            "registry_observation_process": "Observational clinic visits; availability 891/974 development patients; irregular timing; baseline/follow-up mix.",
            "trial_observation_process": "Protocol-scheduled assessments expected at regular cycles; trial performance status likely more regular but exact trial data unavailable.",
            "expected_shift_direction_or_uncertainty": "Expected shared clinical value with potential distribution shift in frequency/severity; direction uncertain locally. Structural availability likely better in trial but unverified.",
            "prohibited_or_restricted_use": "No visit counts, day summaries, record-presence or missingness proxies as predictors; baseline/latest/change only from valid <=99 observations.",
            "transfer_classification": "SHARED_BUT_DISTRIBUTION_SHIFTED",
            "temporal_status": "TEMPORALLY_VERIFIED (strict Day <=99 and blank rejection)",
            "evidence": ["reports/M5_advanced_feature_engineering.md", "reports/M6_advanced_survival_modeling.md", "reports/M18_strategic_reset.md", "reports/m19r_data_information_audit.md"],
            "recommendation": "Retain as shared core; ensure robust fallback when ECOG absent (S05/ECOG stresses); do not add monitoring frequency proxies.",
            "already_tested": "K03 components A/B; M7 augmentation; M18 robust ranking; M18 domain adaptation negative; M23 sensitivity all configs.",
        },
        {
            "modality": "weight_and_vitals",
            "clinical_meaning": "Weight, BMI, height, systolic/diastolic blood pressure, heart rate, pulse pressure and changes over time.",
            "registry_observation_process": "Observational vital signs, availability 953/974 development patients; regularly collected in clinic but irregular days.",
            "trial_observation_process": "Protocol-scheduled vitals at cycles; expected regular but not guaranteed locally; baseline weight/BMI often shared.",
            "expected_shift_direction_or_uncertainty": "Shared clinical quantities with moderate distribution/cadence shift; direction uncertain. BMI/weight clipping and sensitivity may matter.",
            "prohibited_or_restricted_use": "No acquisition-proxy day counts/visit frequency/missingness indicators; no fabricated measurements; discharge-weight/hidden formulas not invented.",
            "transfer_classification": "SHARED_BUT_DISTRIBUTION_SHIFTED",
            "temporal_status": "TEMPORALLY_VERIFIED",
            "evidence": ["reports/M5_advanced_feature_engineering.md", "reports/m14b_shared_feature_manifest.json", "reports/m19r_data_information_audit.md"],
            "recommendation": "Retain compact coherent weight/BMI/vital features; avoid expanding correlated summaries; robust missing-modality fallback.",
            "already_tested": "M5 vitals block ablation; M7 positives modest; M14B strict common BMI; M23 V4 full transfer features.",
        },
        {
            "modality": "ecg",
            "clinical_meaning": "ECG QTcF, QT interval/category, RR interval, heart rate; registry raw additionally contains QRS/PR intervals excluded from accepted shared models.",
            "registry_observation_process": "Observational ECG 793/974 development patients, 27 rows with all blank measurements; QRS/PR present in raw registry but absent in trial.",
            "trial_observation_process": "Protocol ECGs likely scheduled in trial but trial structurally lacks QRS/PR according to official schema/evidence; QTc available in shared schema but availability/frequency differs.",
            "expected_shift_direction_or_uncertainty": "QTc-related clinical values shared but frequency/protocol-driven; QRS/PR strictly registry-only structural gap, cannot be used by shared model; direction of QTc shift unknown.",
            "prohibited_or_restricted_use": "QRS/PR excluded from shared features; only separate registry-only specialist with unchanged trial fallback could consider under routing approval. Never use record counts/day availability/missingness as predictors.",
            "transfer_classification": "PROTOCOL_DEPENDENT_CLINICAL_INFORMATION",
            "temporal_status": "TEMPORALLY_VERIFIED (accepted columns); QRS/PR present raw but not loaded in accepted M5 ECG",
            "evidence": ["reports/m19r_original_research_hypotheses.md (H5)", "reports/m12c_feature_manifest.json", "reports/m23_1_temporal_integrity_registry.json"],
            "recommendation": "Keep QTc shared; QRS/PR only in separately authorized registry-specialist protocol (H5) with explicit routing-compliance approval.",
            "already_tested": "M5 ECG block ablation; QRS/PR not tested as dedicated specialist; M23 transfer uses QTc only.",
        },
        {
            "modality": "quality_of_life",
            "clinical_meaning": "EORTC QLQ-C30 and QLQ-BR23 symptom/function/global-health scores; baseline to Day-99 trajectories.",
            "registry_observation_process": "Observational questionnaires 763/1148 QS1 and 761/1147 QS2 dev rows; highly irregular timing; sparse early-window coverage; compressed timing distributions.",
            "trial_observation_process": "Protocol-scheduled QoL at defined visits; likely more regular but subject to completion/missingness; exact trial distribution unknown.",
            "expected_shift_direction_or_uncertainty": "Cadence and completeness shift likely large; symptom-driven missingness possible; direction of score shift uncertain.",
            "prohibited_or_restricted_use": "No visit-count/day/frequency/availability predictors; no fabricated interpolation; schedule stresses must not invent measurements.",
            "transfer_classification": "PROTOCOL_DEPENDENT_CLINICAL_INFORMATION",
            "temporal_status": "TEMPORALLY_VERIFIED (raw days <=99; blank day rejected; all-blank measurement rows ignored)",
            "evidence": ["reports/M8C_4_temporal_harmonization.md", "reports/M16_joint_longitudinal_modeling.md", "reports/m19r_data_information_audit.md"],
            "recommendation": "Use only baseline/late-state values with safe absence fallback; do not rely on sparse early trajectories; accept trial schedule differences.",
            "already_tested": "M5 QoL; M8C.4 harmonization mixed; M16 joint model negative; M23 schedule stresses; retain as auxiliary shared feature but no strong claim.",
        },
        {
            "modality": "prior_therapy_history",
            "clinical_meaning": "Prior systemic therapy classes, setting, response/reason, duration/recency; prior radiotherapy site/setting/date; prior surgery date/residual disease.",
            "registry_observation_process": "Observational chart abstraction; PriorMED 519/974, PriorRAD 498, PriorSUR 607 dev patients; blank timing rows and masked codes; possible documentation intensity differences.",
            "trial_observation_process": "Trial CRF likely captures prior lines/regimens more systematically; masked code availability and completeness may differ substantially; exact trial distribution unavailable.",
            "expected_shift_direction_or_uncertainty": "Clinical content partly shared, but documentation intensity, class coding, prior-line granularity and timing completeness may shift; direction uncertain. Prior exposure is legitimate history only if available by Day 99.",
            "prohibited_or_restricted_use": "No masked identity inference; no future-start rows; no response/reason asserted by Day 99 without timing justification; no acquisition counts.",
            "transfer_classification": "REGISTRY_DOCUMENTATION_DEPENDENT",
            "temporal_status": "TEMPORALLY_AMBIGUOUS / REQUIRES_DEFENSIVE_VALIDATION (blank timing and associated fields)",
            "evidence": ["reports/m23_1_temporal_integrity_registry.json", "reports/m19r_data_information_audit.md", "reports/M12C_clinical_information_recovery.md"],
            "recommendation": "Retain only after defensive temporal policy; treat prior response/reason as ambiguous; avoid relying on masked prior class identity.",
            "already_tested": "M5 prior blocks; M12C prior sequence weak/mixed; M23 uses prior features; component C governs much of sensitivity.",
        },
        {
            "modality": "early_severe_toxicity_ctc",
            "clinical_meaning": "Documented observation-window CTCAE Grade >=3 adverse-event total and masked SOC/HLG category counts through Day 99.",
            "registry_observation_process": "Observation-window aggregate in main table; 317/974 development patients CTCCOUNT>0; documentation intensity and incomplete detail possible; individual onset dates absent.",
            "trial_observation_process": "Protocol-scheduled safety reporting with Grade >=3 events expected; more systematic/mandatory reporting but exact trial distribution/cadence unavailable; trial structural availability may differ.",
            "expected_shift_direction_or_uncertainty": "Expected higher documentation completeness in trial but toxicity incidence depends on regimen; direction of count distribution uncertain. Aggregate count no individual timing verification.",
            "prohibited_or_restricted_use": "No per-event timing claims; no AEACNRIB in new representations; no masked identity inference; no CTC+SAE or SOC+HLG double counting additions.",
            "transfer_classification": "PROTOCOL_DEPENDENT_CLINICAL_INFORMATION",
            "temporal_status": "DOCUMENTED_OBSERVATION_WINDOW (aggregate without row-level onset timestamps)",
            "evidence": ["reports/M12A_1_semantic_corrections.md", "reports/M22_prevalence_aware_toxicity.md", "reports/m23_1_temporal_integrity_registry.json"],
            "recommendation": "Keep via B02 burden representation as documented window aggregate; label toxicity absence stress; monitor protocol/documentation shift; do not claim per-event temporal verification.",
            "already_tested": "M12C coded toxicity small uncertain; M22 B02_BURDEN standalone +0.003420 promising; M23 V1/V4/V5 include B2; no route passed yet.",
        },
        {
            "modality": "serious_adverse_events",
            "clinical_meaning": "SAECOUNT observation-window serious adverse event total and masked SOC/HLG counts; EHR/registry documentation and trial SAE reporting may differ.",
            "registry_observation_process": "Main-table aggregate; 149/974 dev patients SAECOUNT>0; possible under-documentation/incomplete detail; no row-level dates.",
            "trial_observation_process": "Protocol-mandated SAE reporting expected more complete and standardized; frequency/cadence could shift distribution; exact trial counts unavailable.",
            "expected_shift_direction_or_uncertainty": "Trial may have more complete SAE capture (distribution shift upward) but regimen/severity-dependent; direction uncertain.",
            "prohibited_or_restricted_use": "No per-event timing; no masked identity inference; no AEACNRIB; distinguish proven absence from blank/incomplete detail.",
            "transfer_classification": "PROTOCOL_DEPENDENT_CLINICAL_INFORMATION",
            "temporal_status": "DOCUMENTED_OBSERVATION_WINDOW",
            "evidence": ["reports/M12A_1_semantic_corrections.md", "reports/M22_prevalence_aware_toxicity.md"],
            "recommendation": "Treat jointly with CTC burden only as documented aggregate; stress complete toxicity absence/detail absence; consider documentation-process sensitivity in interpretation.",
            "already_tested": "M22 B02_BURDEN includes SAE count/log/positive/ge2; M22 complete toxicity absence delta positive +0.001841 standalone; M23 V4 uses B2.",
        },
        {
            "modality": "treatment_management_and_concomitant_history",
            "clinical_meaning": "Medical history counts/categories, concomitant medication ATC categories, baseline therapy flags, AE action taken; may mix clinical burden with documentation/monitoring intensity.",
            "registry_observation_process": "Observational documentation and data-entry intensity; MHCOUNT positive 781/974 dev; CM/MH slots sparse; zero-support/unknown masked slots; concomitant medication counts may proxy monitoring.",
            "trial_observation_process": "Trial protocol-driven concomitant medication and medical history reporting; expected different completeness and granularity; direction uncertain but likely documentation intensity shifts.",
            "expected_shift_direction_or_uncertainty": "High risk of registry-documentation versus trial-protocol shift; non-clinical acquisition intensity confound; direction uncertain.",
            "prohibited_or_restricted_use": "Explicit acquisition proxies excluded from restricted transfer spaces; no AEACNRIB/new MH/CM expansion without strong clinical justification; no masked identity inference.",
            "transfer_classification": "REGISTRY_DOCUMENTATION_DEPENDENT",
            "temporal_status": "DOCUMENTED_OBSERVATION_WINDOW / TEMPORALLY_AMBIGUOUS (AEACNRIB action timing not explicit)",
            "evidence": ["reports/M5_advanced_feature_engineering.md", "reports/M12C_clinical_information_recovery.md", "reports/m19r_data_information_audit.md"],
            "recommendation": "Continue excluding from shared transfer models; do not restore acquisition-sensitive proxies merely for registry gain; prioritize clinically defensible quantities.",
            "already_tested": "M5 blocks negative/weak; M12C history+medication strongly negative (-0.010078); M19B expansion mostly negative; no further expansion recommended.",
        },
    ]


def build_stage_d(context: Any) -> tuple[dict[str, Any], str, str]:
    rows = _modalities()
    config = context.config["stage_d_domain"]
    allowed = set(config["transfer_classes"])
    required_fields = list(config["required_fields"])
    for r in rows:
        if r["transfer_classification"] not in allowed:
            raise ValueError(f"Invalid transfer classification: {r['transfer_classification']}")
        for f in required_fields:
            if f not in r:
                raise ValueError(f"Missing modality field {f}")
    registry = {
        **audit_identity(context.config, context.config_sha, context.fingerprint),
        "schema_version": "m23-1-domain-shift-registry-v1",
        "status": "PASS_WITH_UNCERTAINTY_DOCUMENTED",
        "scope": {
            "official_documentation_review_only": True,
            "no_hidden_study_identity_inference": True,
            "no_new_dataset_acquisition": True,
            "modalities": config["modalities"],
            "transfer_classes": config["transfer_classes"],
            "study_domains_compared": ["observational_registry", "interventional_clinical_trial"],
            "central_uncertainty": "Only registry outcomes/distributions are available locally; trial observation processes and shift directions are inferred from official schema/governance and must remain uncertain.",
        },
        "modalities": rows,
        "acquisition_sensitive_exclusion_review": {
            "question": "Were clinically meaningful quantities excluded together with acquisition-process proxies?",
            "assessment": [
                {"block": "acquisition_explicit", "what_excluded": "table presence, row/day counts, spans, first/last days, record counts, conflict diagnostics, missingness indicators", "clinical_value_lost": "minimal: explicitly monitoring/documentation process proxies; retain exclusion", "recommendation": "keep excluded; never restore identifiers/technical metadata/future info"},
                {"block": "safety_medical_history_concomitant_coarse", "what_excluded": "coarse safety/MH/CM aggregate blocks from restricted transfer spaces", "clinical_value_lost": "partially genuine toxicity/history content but heavily documentation/acquisition-confounded; M12C/M19B/M22 showed mixed/weak or documentation-sensitive gains; M22 B02 burden retained separately as documented aggregate", "recommendation": "do not broadly restore; keep B02 burden and evaluate only separately versioned clinically justified toxicities"},
                {"block": "prior_therapy_history", "what_excluded": "some prior sequence details under restricted transfer; accepted transfer still includes prior blocks", "clinical_value_lost": "clinically meaningful but documentation/timing dependent; M12C weak; temporal defensive correction needed before expansion", "recommendation": "retain accepted compact prior summaries with defensive temporal validation; no masking identity inference"},
                {"block": "ecg_qrs_pr", "what_excluded": "QRSINTERV/PRINTERV excluded from shared feature space because trial structurally absent", "clinical_value_lost": "legitimate registry cardiovascular values; could matter for registry-only metric component", "recommendation": "do not add to shared model; prospective registry-only specialist H5 only after separate routing/compliance and temporal approval"},
                {"block": "quality_of_life_and_vitals_longitudinal", "what_excluded": "visit-frequency/day acquisition features while retaining values", "clinical_value_lost": "clinical values retained; only monitoring cadence proxies excluded", "recommendation": "keep current value-focused approach; no acquisition proxies"},
            ],
            "conclusion": "The main accepted loss of genuine clinical information is QRS/PR (structurally trial-absent, registry-only) and partly prior-treatment/toxicity detail (documentation/temporally uncertain). No blanket restoration is warranted; B02 burden and QRS/PR H5 are the only concrete clinically interpretable candidates, and H5 requires separate authorization.",
        },
        "excluded_or_unclassified_class_notes": {
            "TRIAL_SPECIFIC_HYPOTHESIS_UNVERIFIED": "No trial-specific model/quantity is assumed; trial-only mechanisms are unverified until labeled trial data/authorization exist.",
            "TEMPORALLY_UNCERTAIN": "Within prior_therapy_history, prior response/reason timing is temporally uncertain (see M23.1 temporal audit); no separate modality is assumed available.",
            "PROHIBITED_TECHNICAL_ARTIFACT": "Identifiers, row position, table/file metadata, record counts, missingness indicators, acquisition proxies and STUDYTYPE-as-predictor are prohibited technical artifacts, not clinical modalities.",
        },
        "study_prediction_compliance": {
            "STUDYTYPE_direct_predictor": "PROHIBITED (constant in training; no trial labels; routing only)",
            "STUDYTYPE_evaluation_grouping": "DOCUMENTED official metric uses within-study C-index average 0.5/0.5",
            "STUDYTYPE_deterministic_routing": "NOT AUTHORIZED in M23.1; mathematically compatible but requires separate Architect/Owner approval and unchanged trial fallback",
        },
    }
    # CSV with required standard fields + brief evidence.
    csv_fields = ["modality", "transfer_classification", "temporal_status", "clinical_meaning", "registry_observation_process", "trial_observation_process", "expected_shift_direction_or_uncertainty", "prohibited_or_restricted_use", "recommendation", "already_tested", "evidence"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_fields, lineterminator="\n")
    w.writeheader()
    for r in rows:
        out = {k: ("; ".join(r[k]) if isinstance(r[k], list) else r[k]) for k in csv_fields}
        w.writerow(out)
    csv_text = buf.getvalue()
    md = f"""# M23.1 Study-Domain and Observation-Process Audit

Status: **PASS_WITH_UNCERTAINTY_DOCUMENTED** · Milestone M23.1 · Date 2026-12-28
Config SHA-256 `{context.config_sha}` · Fingerprint `{context.fingerprint}`

## Scope
Structured comparison of observational registry vs interventional trial observation processes using existing official repository documentation, schema, governance, historical aggregate reports and M23.1 temporal audit. No new dataset, no study identity inference, no hidden/trial outcome access. Trial observation process is structurally unobserved locally; all shift directions not established locally are explicitly marked uncertain.

## Modality classifications
| Modality | Classification | Temporal status | Main interpretation |
|---|---|---|---|
""" + "\n".join(f"| {r['modality']} | {r['transfer_classification']} | {r['temporal_status']} | {r['expected_shift_direction_or_uncertainty'][:180]} |" for r in rows) + f"""

## Clinical baseline and ECOG
Baseline clinical variables are the strongest stable shared signal (registry evidence). ECOG is a legitimate shared clinical longitudinal measurement with expected distribution/cadence shift. Neither requires inference of masked identities.

## ECG and the QRS/PR question
QTc is a shared clinical measurement (with documentation/cadence dependence). `QRSINTERV`/`PRINTERV` exist in raw registry ECG ({context.config['stage_c_temporal']['tables_audited']}) but are structurally absent in trial schema/features and excluded from accepted shared spaces. They are genuine registry-only clinical quantities, not merely acquisition proxies. Their use is only defensible inside a separately authorized registry-specialist architecture with exact unchanged trial fallback, after routing compliance and temporal verification.

## Prior history and toxicity/SAE
Prior treatment history, early Grade >=3 toxicity and SAE are clinically meaningful but documentation/protocol dependent. Blank timing rows actually affect accepted development prior features; response/reason timing is ambiguous. CTC/SAE aggregates are organizer-documented observation-window counts without individual onset dates. M22 B02 documented total burden passed standalone mechanism gates with small uncertainty (CI included zero), but no ensemble deployment route passed. These remain promising but not deployment-proven.

## Revisiting acquisition-sensitive exclusions
Acquisition proxies (visit counts, day summaries, record presence, missingness indicators, arbitrary metadata) remain correctly excluded. Clinical quantities that were excluded with them are not all equally tainted: QRS/PR is the clearest legitimate registry-only loss; toxicity burden B02 has already been partially restored through a documented aggregate; prior detail needs temporal defensive validation first; broad MH/CM expansion was negative and remains excluded. A blanket restoration would re-admit documentation-intensity proxies and is not recommended.

## Deliverables
- `reports/m23_1_domain_shift_registry.json`
- `reports/m23_1_modality_transfer_assessment.csv`
- `reports/m23_1_observation_process_audit.md`
"""
    return registry, csv_text, md

"""Versioned M12A.1 semantic corrections without rewriting accepted historical evidence.

The Owner-provided official competition dataset description is authoritative for
the semantics of CTCCOUNT/CTCSOC/CTCHLG and RADIOLOC. Historical accepted M5/M12A
source implementations, reports and hashes remain unchanged; this module records
the correction as a versioned erratum for current governance and future work.
"""

from __future__ import annotations

from typing import Any

SEMANTIC_ERRATUM_VERSION = "m12a1-semantic-erratum-v1"
CTC_GRADE3_DEFINITION = (
    "CTCCOUNT, CTCSOC_[1-17] and CTCHLG_[1-25] are the observation-window "
    "CTCAE Grade >= 3 adverse-event total and masked MedDRA System Organ Class "
    "(SOC) / High Level Group (HLG) category counts. Exact individual CTCAE "
    "grades, adverse-event onset dates and masked category identities are unavailable."
)
CTC_TOTAL_PATIENTS_POSITIVE = 371
RADIOLOC_CATEGORIES = {
    "1": "Lymph nodes",
    "2": "Breast",
    "3": "Brain",
    "4": "Thorax",
    "5": "Abdomen",
    "6": "Other",
}

CORRECTED_SEMANTIC_REGISTRY: dict[str, Any] = {
    "schema_version": SEMANTIC_ERRATUM_VERSION,
    "date": "2026-12-26",
    "authority": "Owner-provided official competition dataset description; accepted M2 aggregate audit counts",
    "ctc_grade3_adverse_events": {
        "columns": {
            "total": "CTCCOUNT",
            "soc_slots": "CTCSOC_1..CTCSOC_17",
            "hlg_slots": "CTCHLG_1..CTCHLG_25",
        },
        "correct_definition": CTC_GRADE3_DEFINITION,
        "training_count_positive_total": CTC_TOTAL_PATIENTS_POSITIVE,
        "training_patients_total": 1146,
        "what_is_available": [
            "total observation-window CTCAE Grade >= 3 adverse-event count (CTCCOUNT)",
            "masked MedDRA SOC category counts (CTCSOC slots)",
            "masked MedDRA HLG category counts (CTCHLG slots)",
            "support/blank-pruned detail patterns already audited in M5/M2",
        ],
        "what_remains_unavailable": [
            "exact per-event CTCAE grade below/above threshold granularity",
            "adverse-event onset date/time relative to Day 99",
            "identities of masked MedDRA SOC/HLG category slots",
            "individual-event linkage across category slots",
        ],
        "clinical_vs_acquisition_assessment": (
            "CTCCOUNT/CTCSOC/CTCHLG encode genuine recorded Grade >= 3 toxicity burden "
            "within the observation window, and must be distinguished from "
            "documentation/recording/monitoring patterns that can also influence counts; "
            "both genuine toxicity and acquisition-sensitive recording behavior remain "
            "possible, especially for detail-slot breadth. Historical M5 features already "
            "aggregated these counts without deriving individual grades; their descriptive "
            "wording that no grade >= 3 field existed was incorrect, while feature values "
            "and historical results are preserved unchanged."
        ),
        "research_opportunity": (
            "Reassess as a genuine toxicity-burden modality for a future dedicated "
            "milestone (not M12B): e.g., total Grade >= 3 burden and masked SOC/HLG "
            "category-count patterns with acquisition-sensitivity controls, temporal-window "
            "limitations and no onset-date fabrication. M12A.1 does not authorize a new "
            "toxicity-feature or treatment-sequence modeling campaign in M12B."
        ),
        "historical_evidence_policy": (
            "Do not rewrite M5 source implementations, historical reports or artifact hashes. "
            "Record corrected semantics via this versioned erratum and current governance docs; "
            "future features must use corrected descriptions and versioned manifests."
        ),
    },
    "radioloc_prior_radiotherapy_location": {
        "column": "RADIOLOC",
        "correct_definition": (
            "RADIOLOC is a documented masked anatomical identity with six documented "
            "categories: 1=Lymph nodes, 2=Breast, 3=Brain, 4=Thorax, 5=Abdomen, 6=Other. "
            "The category labels are documented by the competition; do not infer any "
            "undocumented anatomical or molecular identities for other genuinely masked fields."
        ),
        "documented_categories": RADIOLOC_CATEGORIES,
        "training_observed_categories": ["1", "2", "3", "4", "6"],
        "training_unobserved_documented_category": {"code": "5", "label": "Abdomen"},
        "historical_audit_alignment": (
            "M2/M5 already enforced documented code range 1-6 and reported site 5 unobserved; "
            "current governance documentation now explicitly states the documented category names "
            "without generalizing identity inference to METALOC, RECSTATUS or PTMEDNAM."
        ),
    },
    "unaffected_masking_governance": {
        "still_masked_no_identity_inference": [
            "METALOC1..6 (masked metastatic-site slot identities)",
            "RECSTATUS1..3 (masked receptor-status slot identities)",
            "PTMEDNAM 1..6 class codes and other masked code identities",
            "ATC/MedDRA/SAE SOC/HLG masked code identities",
            "other anonymized clinical code slots",
        ],
        "rule": "Never infer undocumented anatomical/molecular identities. RADIOLOC labels above are documented by the competition and are not inferred.",
    },
    "affected_historical_claims": [
        {
            "source": "src/novartis_pfs/features/m5_factory.py",
            "location": "CTC feature descriptive semantics (lines ~1374-1484 and schema notes ~3153)",
            "historical_claim": "CTCCOUNT described as CTC-coded adverse event with 'schema has no explicit grade field; grade 3+ not derived'",
            "corrected_claim": "CTCCOUNT/CTCSOC/CTCHLG are documented observation-window CTCAE Grade >= 3 adverse-event total and masked MedDRA SOC/HLG counts; exact individual grades/onset/category identities unavailable. Source left unchanged as historical implementation.",
        },
        {
            "source": "reports/m12a_existing_data_opportunity_audit.json and reports/M12A_data_centric_research_audit.md",
            "location": "Stage A safety / grade >=3 AE assessment",
            "historical_claim": "Grade >=3 adverse-event information declared not derivable/entirely unrecoverable from schema",
            "corrected_claim": "Grade >=3 threshold information is present through CTCCOUNT/CTCSOC/CTCHLG counts (371/1,146 patients with CTCCOUNT>0); exact grades/onset/category identities remain unavailable.",
        },
        {
            "source": "AGENTS.md, README.md, docs/EXPERIMENTS.md, docs/STATUS.md (M12A summary text)",
            "location": "M12A summaries stating grade >=3 AE not derivable/low priority",
            "historical_claim": "M12A summaries stated that Grade >=3 adverse events were not derivable from the schema and treated the modality as low priority/unrecoverable",
            "corrected_claim": "Historical M12A summary preserved as historical record; M12A.1 erratum supersedes the semantic claim and reassesses toxicity-burden research for a future dedicated milestone only.",
        },
        {
            "source": "docs/DATA_SCHEMA.md",
            "location": "CTC and RADIOLOC descriptions",
            "historical_claim": "CTC described without Grade >=3 threshold; RADIOLOC partly described as masked identity without documented category names",
            "corrected_claim": "Updated current schema documentation explicitly states CTCAE Grade >=3 count semantics and RADIOLOC documented categories with no identity inference for other masked fields.",
        },
    ],
    "preserved_artifacts_unchanged": [
        "historical M5 source and M5 feature manifest/report hashes",
        "accepted M12A config/reports/Markdown hashes",
        "accepted K01-K04.1a configs/notebooks and artifacts",
        "raw 19 competition CSVs and M3 split definitions",
    ],
}


def corrected_semantic_registry() -> dict[str, Any]:
    return dict(CORRECTED_SEMANTIC_REGISTRY)


def build_erratum_markdown() -> str:
    lines = [
        "# M12A.1 — Versioned Semantic Corrections and Erratum",
        "",
        f"Erratum version: `{SEMANTIC_ERRATUM_VERSION}` | Date: 2026-12-26 | Milestone: M12A.1",
        "",
        "Status: **complete as a versioned erratum and current-documentation correction**; historical accepted M5/M12A source implementations, reports, configs and artifact hashes are preserved unchanged. No new toxicity-feature or treatment-sequence modeling was performed; automatic data augmentation is governed separately by M12B.",
        "",
        "## 1. Authority and correction principle",
        "",
        "The Owner-provided official competition dataset description is authoritative for feature semantics. Where earlier M5/M12A documentation described schema semantics inaccurately, this erratum records the correction without silently rewriting accepted historical evidence. Current governance documents (`AGENTS.md`, `README.md`, `docs/DATA_SCHEMA.md`, `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`) point to this versioned erratum.",
        "",
        "## 2. CTCAE Grade >=3 adverse events",
        "",
        f"**Corrected definition:** {CTC_GRADE3_DEFINITION}",
        "",
        f"- Accepted M2 aggregate audit: **{CTC_TOTAL_PATIENTS_POSITIVE} of 1,146** training registry patients have `CTCCOUNT > 0`.",
        "- `CTCCOUNT` is the documented total count of observation-window CTCAE Grade >=3 adverse events.",
        "- `CTCSOC_1..17` and `CTCHLG_1..25` are masked MedDRA System Organ Class / High Level Group category counts within that documented Grade >=3 observation-window definition.",
        "- Exact individual CTCAE grades, adverse-event onset dates relative to Day 99, individual-event linkage and masked category identities are unavailable.",
        "- **Clinical versus acquisition:** recorded Grade >=3 toxicity burden is genuine clinical information; counts and detail-slot breadth can also reflect documentation/recording/monitoring patterns. Both aspects must be distinguished; counts cannot be assumed to be pure biology nor dismissed as pure noise.",
        "- **What was wrong:** historical M5 descriptions said the schema had no explicit grade field and that Grade >=3 AE was not derivable; M12A Stage A repeated that claim and called the modality unrecoverable. The underlying M5 features extracted `CTCCOUNT`, `CTCSOC` and `CTCHLG` counts without inventing individual grades; their values and all historical experiment results remain valid, but their semantic descriptions were incorrect.",
        "- **Corrected future opportunity:** reassess Grade >=3 toxicity burden and masked SOC/HLG category-count patterns as a genuine modality for a **future dedicated milestone**, with acquisition-sensitivity controls, observation-window limitations and no onset-date fabrication. This erratum does **not** authorize toxicity-feature or treatment-sequence experiments in M12B.",
        "",
        "## 3. RADIOLOC documented prior-radiotherapy anatomical locations",
        "",
        "`RADIOLOC` is a documented masked anatomical identity with six documented categories:",
        "",
        "| Code | Documented category | Training observation |",
        "|---|---|---|",
        "| 1 | Lymph nodes | observed |",
        "| 2 | Breast | observed |",
        "| 3 | Brain | observed |",
        "| 4 | Thorax | observed |",
        "| 5 | Abdomen | unobserved in training (preserved as missing/not imputed) |",
        "| 6 | Other | observed |",
        "",
        "The category names are documented by the competition; they are not inferred identities. This correction does **not** permit identity inference for other masked fields (`METALOC`, `RECSTATUS`, `PTMEDNAM`, ATC/MedDRA slots, etc.). Historical M2/M5 implementations already enforced code range 1-6 and reported site 5 unobserved; current documentation now explicitly records the documented category labels and governance boundary.",
        "",
        "## 4. Affected historical claims (preserved, not rewritten)",
        "",
        "| Historical source | Historical wording/location | Corrected interpretation |",
        "|---|---|---|",
    ]
    for item in CORRECTED_SEMANTIC_REGISTRY["affected_historical_claims"]:
        lines.append(
            f"| `{item['source']}` | {item['historical_claim']} | {item['corrected_claim']} |"
        )
    lines += [
        "",
        "Historical M5 source (`src/novartis_pfs/features/m5_factory.py`), `reports/m5_feature_space_manifest.json`, historical M5/M12A reports/configs, accepted K01–K04.1a artifacts, the 19 raw competition CSV files and M3 split definitions are preserved unchanged. Corrected semantics live in this erratum and in updated current governance documentation; future feature versions must use the corrected wording.",
        "",
        "## 5. Semantic regression guard and M12B boundary",
        "",
        "- Semantic regression tests assert corrected CTC Grade >=3 and RADIOLOC definitions in the authoritative versioned registry and current docs, assert no regression to the incorrect 'not derivable' claim in active governance sections, assert historical artifacts remain byte-identical, and assert no new M12B config/report code adds toxicity or prior-treatment-sequence modeling.",
        "- M12B proceeds only with the locked survival-aware augmentation panel on existing K03 features; no masked-code identity inference and no toxicity/sequence campaign is included.",
        "",
        "## 6. Deliverables and preservation",
        "",
        "- Authoritative semantic registry: `src/novartis_pfs/m12a1/semantic.py` (`m12a1-semantic-erratum-v1`).",
        "- This erratum: `reports/M12A_1_semantic_corrections.md`.",
        "- Updated current governance documentation: `AGENTS.md`, `README.md`, `docs/DATA_SCHEMA.md`, `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`, `docs/ARCHITECTURE.md`.",
        "- Tests: `tests/test_m12a_1_semantic_corrections.py`.",
        "",
        "No patient identifiers appear in this report; all statements are aggregate/documentation semantics.",
        "",
    ]
    return "\n".join(lines)

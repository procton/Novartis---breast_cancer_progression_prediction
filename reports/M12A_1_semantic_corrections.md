# M12A.1 — Versioned Semantic Corrections and Erratum

Erratum version: `m12a1-semantic-erratum-v1` | Date: 2026-12-26 | Milestone: M12A.1

Status: **complete as a versioned erratum and current-documentation correction**; historical accepted M5/M12A source implementations, reports, configs and artifact hashes are preserved unchanged. No new toxicity-feature or treatment-sequence modeling was performed; automatic data augmentation is governed separately by M12B.

## 1. Authority and correction principle

The Owner-provided official competition dataset description is authoritative for feature semantics. Where earlier M5/M12A documentation described schema semantics inaccurately, this erratum records the correction without silently rewriting accepted historical evidence. Current governance documents (`AGENTS.md`, `README.md`, `docs/DATA_SCHEMA.md`, `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`) point to this versioned erratum.

## 2. CTCAE Grade >=3 adverse events

**Corrected definition:** CTCCOUNT, CTCSOC_[1-17] and CTCHLG_[1-25] are the observation-window CTCAE Grade >= 3 adverse-event total and masked MedDRA System Organ Class (SOC) / High Level Group (HLG) category counts. Exact individual CTCAE grades, adverse-event onset dates and masked category identities are unavailable.

- Accepted M2 aggregate audit: **371 of 1,146** training registry patients have `CTCCOUNT > 0`.
- `CTCCOUNT` is the documented total count of observation-window CTCAE Grade >=3 adverse events.
- `CTCSOC_1..17` and `CTCHLG_1..25` are masked MedDRA System Organ Class / High Level Group category counts within that documented Grade >=3 observation-window definition.
- Exact individual CTCAE grades, adverse-event onset dates relative to Day 99, individual-event linkage and masked category identities are unavailable.
- **Clinical versus acquisition:** recorded Grade >=3 toxicity burden is genuine clinical information; counts and detail-slot breadth can also reflect documentation/recording/monitoring patterns. Both aspects must be distinguished; counts cannot be assumed to be pure biology nor dismissed as pure noise.
- **What was wrong:** historical M5 descriptions said the schema had no explicit grade field and that Grade >=3 AE was not derivable; M12A Stage A repeated that claim and called the modality unrecoverable. The underlying M5 features extracted `CTCCOUNT`, `CTCSOC` and `CTCHLG` counts without inventing individual grades; their values and all historical experiment results remain valid, but their semantic descriptions were incorrect.
- **Corrected future opportunity:** reassess Grade >=3 toxicity burden and masked SOC/HLG category-count patterns as a genuine modality for a **future dedicated milestone**, with acquisition-sensitivity controls, observation-window limitations and no onset-date fabrication. This erratum does **not** authorize toxicity-feature or treatment-sequence experiments in M12B.

## 3. RADIOLOC documented prior-radiotherapy anatomical locations

`RADIOLOC` is a documented masked anatomical identity with six documented categories:

| Code | Documented category | Training observation |
|---|---|---|
| 1 | Lymph nodes | observed |
| 2 | Breast | observed |
| 3 | Brain | observed |
| 4 | Thorax | observed |
| 5 | Abdomen | unobserved in training (preserved as missing/not imputed) |
| 6 | Other | observed |

The category names are documented by the competition; they are not inferred identities. This correction does **not** permit identity inference for other masked fields (`METALOC`, `RECSTATUS`, `PTMEDNAM`, ATC/MedDRA slots, etc.). Historical M2/M5 implementations already enforced code range 1-6 and reported site 5 unobserved; current documentation now explicitly records the documented category labels and governance boundary.

## 4. Affected historical claims (preserved, not rewritten)

| Historical source | Historical wording/location | Corrected interpretation |
|---|---|---|
| `src/novartis_pfs/features/m5_factory.py` | CTCCOUNT described as CTC-coded adverse event with 'schema has no explicit grade field; grade 3+ not derived' | CTCCOUNT/CTCSOC/CTCHLG are documented observation-window CTCAE Grade >= 3 adverse-event total and masked MedDRA SOC/HLG counts; exact individual grades/onset/category identities unavailable. Source left unchanged as historical implementation. |
| `reports/m12a_existing_data_opportunity_audit.json and reports/M12A_data_centric_research_audit.md` | Grade >=3 adverse-event information declared not derivable/entirely unrecoverable from schema | Grade >=3 threshold information is present through CTCCOUNT/CTCSOC/CTCHLG counts (371/1,146 patients with CTCCOUNT>0); exact grades/onset/category identities remain unavailable. |
| `AGENTS.md, README.md, docs/EXPERIMENTS.md, docs/STATUS.md (M12A summary text)` | M12A summaries stated that Grade >=3 adverse events were not derivable from the schema and treated the modality as low priority/unrecoverable | Historical M12A summary preserved as historical record; M12A.1 erratum supersedes the semantic claim and reassesses toxicity-burden research for a future dedicated milestone only. |
| `docs/DATA_SCHEMA.md` | CTC described without Grade >=3 threshold; RADIOLOC partly described as masked identity without documented category names | Updated current schema documentation explicitly states CTCAE Grade >=3 count semantics and RADIOLOC documented categories with no identity inference for other masked fields. |

Historical M5 source (`src/novartis_pfs/features/m5_factory.py`), `reports/m5_feature_space_manifest.json`, historical M5/M12A reports/configs, accepted K01–K04.1a artifacts, the 19 raw competition CSV files and M3 split definitions are preserved unchanged. Corrected semantics live in this erratum and in updated current governance documentation; future feature versions must use the corrected wording.

## 5. Semantic regression guard and M12B boundary

- Semantic regression tests assert corrected CTC Grade >=3 and RADIOLOC definitions in the authoritative versioned registry and current docs, assert no regression to the incorrect 'not derivable' claim in active governance sections, assert historical artifacts remain byte-identical, and assert no new M12B config/report code adds toxicity or prior-treatment-sequence modeling.
- M12B proceeds only with the locked survival-aware augmentation panel on existing K03 features; no masked-code identity inference and no toxicity/sequence campaign is included.

## 6. Deliverables and preservation

- Authoritative semantic registry: `src/novartis_pfs/m12a1/semantic.py` (`m12a1-semantic-erratum-v1`).
- This erratum: `reports/M12A_1_semantic_corrections.md`.
- Updated current governance documentation: `AGENTS.md`, `README.md`, `docs/DATA_SCHEMA.md`, `docs/DECISIONS.md`, `docs/EXPERIMENTS.md`, `docs/STATUS.md`, `docs/VALIDATION.md`, `docs/ARCHITECTURE.md`.
- Tests: `tests/test_m12a_1_semantic_corrections.py`.

No patient identifiers appear in this report; all statements are aggregate/documentation semantics.

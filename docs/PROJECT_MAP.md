# Project Map — Authoritative Locations and Reading Paths

Governance-Version: `m25r3-1` | Effective: 2026-12-28 | Navigation aid supporting root `AGENTS.md`.

This map minimizes context consumption while keeping binding rules visible. Start with
root `AGENTS.md` (compact operational contract), then the top current-state block of
`docs/STATUS.md`, then one task reading path below. If a path conflicts with root
`AGENTS.md`, explicit Owner authorization or a later accepted ADR, the higher authority
controls. Historical archives are provenance only, never active instructions.

## Authoritative location map

| Topic | Authoritative locations |
|---|---|
| Competition contract | `docs/COMPETITION.md`, root `AGENTS.md` sections 1/9/10, `docs/VALIDATION.md` section 1 |
| Data specifications and semantic corrections | `docs/DATA_SCHEMA.md`, `reports/M12A_1_semantic_corrections.md`, `src/novartis_pfs/m12a1/semantic.py`, `src/novartis_pfs/data/` |
| Raw data integrity | `data/` (19 tracked CSVs unchanged), `configs/m3_validation.json`, `reports/m3_fold_manifest.json`, `reports/m3_robustness_protocol.json`, `reports/m25r_3_protected_evidence.json` |
| Feature engineering | `src/novartis_pfs/features/{factory,m5_factory,m8c4_temporal}.py`, `src/novartis_pfs/modeling/preprocessing*.py`, `reports/m4_feature_manifest.json`, `reports/m5_feature_space_manifest.json`, `reports/m25r_2_feature_differences.json` |
| Validation and metric | `src/novartis_pfs/validation/{metric,splits,aggregation,isolation,robustness}.py`, `src/novartis_pfs/metric_utils.py`, `docs/VALIDATION.md`, `configs/m3_validation.json`, `reports/m3_*` |
| Model implementations | `src/novartis_pfs/modeling/` (M4–M7 and reference models), `src/novartis_pfs/m8a/`, `m8b/`, `m9*/`, `m12*/`–`m24*/` authoritative campaign packages, `src/novartis_pfs/deployment/k0{1..5}_pipeline.py` |
| Experiment configurations | `configs/` (accepted historical configs immutable; each campaign has a locked config; current thesis configs include `m23_score_normalization_integration.json`, `k05_experimental_calibration.json`, `m25r_2_temporal_integrity.json`) |
| Research campaigns | `src/novartis_pfs/m*/`, `scripts/run_m*_campaign.py`, `reports/m*_*`, milestone Markdown reports under `reports/`; current closed negative research branches listed in `reports/m19r_*`, `reports/m20_*`–`reports/m25r_*` and `docs/EXPERIMENTS.md` |
| Deployment pipelines | `src/novartis_pfs/deployment/k01_pipeline.py`, `k02_pipeline.py`, `k03_pipeline.py`, `k04_pipeline.py`, `k04_1_pipeline.py`, `k04_1a_pipeline.py`, `k05_pipeline.py`, `k06_{pipeline,source_export,notebook,local_worker,notebook_worker,parity,reference,release}.py`; accepted production references K03/K04.1a, current experimental competitive release K06 (accepted T02 full-data architecture), and immutable historical experimental calibration K05 |
| Notebook generation | `src/novartis_pfs/deployment/k0*_notebook.py`, `k0*_source_export.py`, `scripts/generate_k0*_notebook.py`, `notebooks/` (historical), `notebooks/research/`, `notebooks/releases/` |
| Runtime compatibility | `configs/kaggle_native_runtime_profile_registry.json`, `configs/k04_1_kaggle_native_runtime.json`, `configs/k04_1a_kaggle_native_runtime.json`, `reports/k04_1*_native_runtime_profile.json`, `reports/k04_1*_cross_environment_parity.json` |
| Evidence reports | `reports/` (authoritative aggregate-only milestone reports, JSON evidence, CSV comparisons); historical evidence immutable; `reports/M25R_3_governance_and_regression_recovery.md` is the current engineering report; M27A reports are `reports/M27A_statistical_engine_and_calibration.md` and `reports/m27a_proposed_m27b_protocol.md` (design only); M27A.R review is `reports/M27AR_independent_statistical_review.md`; M27B completed evidence is `reports/M27B_ecog_incremental_risk_correction.md` and `reports/m27b_*`; M28 completed evidence is `reports/M28_knowledge_distillation_survival.md` and `reports/m28_*`; M29 completed evidence is `reports/M29_treatment_conditional_survival.md` and `reports/m29_*`; M29.1 corrective evidence is `reports/M29_1_stress_inference_integrity_correction.md` and `reports/m29_1_*`; K06 current release evidence is `reports/K06_treatment_neutral_release_readiness.md` and `reports/k06_*`; M30 completed evidence is `reports/M30_competitive_reference_reconstruction.md` and `reports/m30_*`; M30.1 correction evidence is `reports/M30_1_bootstrap_reporting_correction.md` and `reports/m30_1_*`; M31A audit evidence is `reports/M31A_competitive_architecture_audit.md`, `reports/m31a_*` and `reports/m31b_proposed_protocol.json`; M31B completed evidence is `reports/M31B_independent_study_ensembles.md` and `reports/m31b_*`; M32A audit evidence is `reports/M32A_foundation_dependency_reassessment.md`, `reports/m32a_*`, `reports/m32a_kaggle_native_runtime_diagnostic.py` and `reports/m32b_proposed_protocol.json`; M32B campaign evidence is `reports/M32B_catboost_kernel_competitive.md`, `reports/m32b_*` and `reports/m32b_lightgbm_novelty_review.md` |
| Release inventory | **Current:** `configs/notebook_release_registry.json` validated by `src/novartis_pfs/governance/release_registry.py` and `scripts/verify_project_governance.py`. **Historical M25B.1:** `configs/release_notebook_inventory.json`, `src/novartis_pfs/m25/release_inventory.py`, `reports/k05_release_inventory_audit.json` (preserved unchanged) |
| Current governance and instructions | Root `AGENTS.md`, `docs/GOVERNANCE.md`, `docs/PROJECT_MAP.md`, `docs/STATUS.md` current-state block, `configs/m25r_3_historical_migration.json`, `src/novartis_pfs/governance/` |
| Historical governance archive | `docs/governance/archive/AGENTS_pre_M25R_3.md` (byte-identical pre-M25R.3 archive, historical only), `docs/governance/archive/INDEX.md`, `docs/governance/archive/archive_metadata.json` |
| Security and submission constraints | `docs/SECURITY.md`, `docs/SUBMISSIONS.md`, `docs/COMPETITION.md`, root `AGENTS.md` sections 11–12/20 |
| Decisions and details | `docs/DECISIONS.md` (ADR-001 through ADR-108), `docs/EXPERIMENTS.md`, `docs/ARCHITECTURE.md` |

## Current-state first links

1. `docs/STATUS.md` — **Current project state (M32B)** block at the top.
2. `configs/notebook_release_registry.json` — live notebook inventory.
3. `configs/m25r_3_historical_migration.json` — explicit historical verification migration ledger.
4. `reports/m25r_3_governance_inventory.json` / `reports/m25r_3_governance_traceability.csv` — rule inventory and destinations.
5. `reports/M25R_3_governance_and_regression_recovery.md` — M25R.3 engineering completion report.
6. `reports/M30_competitive_reference_reconstruction.md` and `reports/m30_*` — completed M30 competitive reconstruction/diversification campaign pending review; `reports/M27A_statistical_engine_and_calibration.md` — M27A synthetic statistical engine/calibration report; `reports/m27a_proposed_m27b_protocol.md` — design-only future protocol; `reports/M27B_ecog_incremental_risk_correction.md` and `reports/m27b_*` — completed M27B exploratory comparison pending review; `reports/M28_knowledge_distillation_survival.md` and `reports/m28_*` — completed M28 knowledge-distillation comparison pending review; `reports/M29_treatment_conditional_survival.md` and `reports/m29_*` — completed M29 treatment-conditional/transfer comparison pending review (robustness-dependent results superseded by M29.1); `reports/M29_1_stress_inference_integrity_correction.md` and `reports/m29_1_*` — completed M29.1 stress-inference correction pending review; `reports/M31B_independent_study_ensembles.md` and `reports/m31b_*` — completed M31B independent ensembles pending review (status `M31B_NO_COMPETITIVE_ARCHITECTURE_IDENTIFIED`); `reports/K06_treatment_neutral_release_readiness.md` and `reports/k06_*` — K06 treatment-neutral T02 full-data production release readiness pending Architect review and Owner manual Kaggle execution; `reports/M32A_foundation_dependency_reassessment.md`, `reports/m32a_*`, `reports/m32a_kaggle_native_runtime_diagnostic.py` and `reports/m32b_proposed_protocol.json` — M32A reassessment (status `M32A_OWNER_RUNTIME_DIAGNOSTICS_REQUIRED`; proposed only); `reports/M32B_catboost_kernel_competitive.md`, `reports/m32b_*` and `reports/m32b_lightgbm_novelty_review.md` — M32B native CatBoost/kernel campaign pending review (status `M32B_NO_COMPETITIVE_CANDIDATE_IDENTIFIED`).

## Targeted reading paths

### A. Scientific research milestone
Read: `AGENTS.md` → current-state block in `docs/STATUS.md` → `docs/VALIDATION.md` sections 1–6 → `docs/GOVERNANCE.md` sections 4–5/9 → active milestone prompt/authorization → frozen `configs/m3_validation.json` + `reports/m3_fold_manifest.json` → relevant recent reports for closed/negative branches → `docs/DECISIONS.md` latest ADRs. Do not read the archived AGENTS or every historical report unless the task requires provenance. Never open confirmation outcomes.

### B. Engineering maintenance milestone
Read: `AGENTS.md` → `docs/STATUS.md` current state → `docs/GOVERNANCE.md` sections 12–14 → `docs/PROJECT_MAP.md` (this file) → `src/novartis_pfs/governance/` → `configs/m25r_3_historical_migration.json` → affected test files and protected verifier(s) → `reports/m25r_3_governance_inventory.json`. Identify every manifest protecting a file before editing it; prefer additive, versioned migration over rewriting historical checks.

### C. Independent audit
Read: `AGENTS.md` → `docs/STATUS.md` current state → `docs/COMPETITION.md` + `docs/VALIDATION.md` metric/partition sections → `docs/GOVERNANCE.md` sections 3–9/12 → accepted reports and evidence index `reports/m19r_evidence_index.json`, recent `reports/M2*_*` and `reports/M25R_*` / `M25R_2_*` → `reports/m25r/17_findings_register.json`. Verify raw file hashes, frozen M3 hashes, third-party notebook hash and private artifact hash-only status. Do not modify scientific evidence during audit.

### D. Production notebook milestone
Read: `AGENTS.md` sections 14–16 → `docs/STATUS.md` current state → `docs/GOVERNANCE.md` sections 10–11 → `configs/notebook_release_registry.json` → `configs/kaggle_native_runtime_profile_registry.json` → accepted deployment config (K03/K04.1a or authorized candidate) → `src/novartis_pfs/deployment/` pipeline/source-export/notebook/parity modules → relevant readiness/offline/provenance/parity reports → current K06 notebook / historical K04/K05 notebooks only if reproducing accepted bytes or reviewing release evidence. Confirm release authorization and registry entry before generation; never auto-execute/submit.

### E. New-agent onboarding
Read only: root `AGENTS.md` → top current-state block of `docs/STATUS.md` → `docs/PROJECT_MAP.md` (this file) → `docs/GOVERNANCE.md` as needed. Do not open archived governance or full historical milestone reports for startup. Answer the 20 onboarding questions in `reports/m25r_3_startup_readiness.json`; verify `AGENTS.md` fits instruction budgets (32,768 / 65,536 / 131,072 bytes) and has no automatic-discovery confusion with the archive.

### F. Regression troubleshooting
Read: `AGENTS.md` sections 16/19/21 → `docs/STATUS.md` regression status → `reports/m25r_3_baseline_regression.json` / `m25r_3_final_regression.json` → failing test and fixture → relevant protected manifest/verifier (`src/novartis_pfs/m17a/runner.py`, `m14b`–`m23` protected modules, `m25r_2/protection.py`) → `configs/m25r_3_historical_migration.json` → `src/novartis_pfs/governance/historical_inventory.py`. Never weaken or skip tests. Diagnose historical snapshot vs live release inventory separately; use temporary synthetic repos for destructive registry tests.

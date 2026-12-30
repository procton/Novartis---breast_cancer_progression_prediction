# Detailed Governance Reference

Governance-Version: `m25r3-1` | Effective: 2026-12-28 | Authoritative details supporting root `AGENTS.md`.
Where this document or a historical record conflicts with the current root `AGENTS.md`,
explicit Owner authorization or a later accepted ADR, the later authority controls. The
pre-M25R.3 `AGENTS.md` is preserved only as historical reference at
`docs/governance/archive/AGENTS_pre_M25R_3.md`; it is not active instructions.

## 1. Purpose and precedence

The project builds a reproducible, competition-compliant local-first survival-ranking
solution for the Novartis Breast Cancer Progression Prediction Kaggle competition. The
official score is `0.5 * C_trial + 0.5 * C_registry`, where Harrell's C-index is computed
separately within registry and trial studies using event time `PROGRESSDAY`, event
indicator `PROGRESS` and risk prediction `-prediction` (higher prediction means higher or
earlier progression risk). Competition rules and authorized data-access scope take
precedence over repository convenience. Operational safety and integrity requirements are
permanent; current scope limits such as CPU-only execution are temporary Owner decisions
until explicitly changed.

## 2. Roles and responsibilities

- **Project Owner:** final approval authority for milestones, submission campaigns, data
  access and external-data licensing decisions, resource scope changes, release
  authorization and manual Kaggle execution/submission. The Owner commits no consent to
  data-use agreements on behalf of the project unless explicitly authorized; the Executor
  never accepts third-party agreements.
- **Architect:** sets research strategy, candidate specifications, acceptance criteria,
  validation and governance review; reads private repository evidence; does not modify
  code or run experiments in this workflow.
- **Executor:** implements only the authorized milestone, runs authorized local tests and
  bounded CPU work, records aggregate evidence, preserves historical artifacts, commits and
  pushes normally to the existing private remote, and stops for review after the milestone.

## 3. Authorization hierarchy and milestone boundaries

1. Competition rules and authorized data-access scope.
2. Explicit Owner authorization for the active milestone (prompt/decision record).
3. Root `AGENTS.md` compact operational contract.
4. This governance reference and accepted ADRs in `docs/DECISIONS.md`.
5. Current state in `docs/STATUS.md`; specialized docs (`ARCHITECTURE`, `VALIDATION`,
   `DATA_SCHEMA`, `EXPERIMENTS`, `ROADMAP`) for their domains.
6. Versioned reports and historical archives for provenance only.

An agent must not autonomously advance to a new milestone, launch a scientific campaign,
acquire data, generate/execute a Kaggle notebook, submit to Kaggle, refit full data for
research, or expand resources beyond the current authorization. Three consecutive failed
or stalled attempts on one objective require stopping and escalation.

## 4. Experiment lifecycle and candidate locking

Every scientific or engineering experiment records before execution: hypothesis, candidate
or change identifier, parent accepted checkpoint, planned implementation change, fixed
validation folds, locked configuration, compute budget, primary metric, robustness
guardrails and acceptance/stop criteria. Configuration and code snapshots are locked before
evaluation; thresholds must not be weakened after observing results. Candidate panels are
explicit and bounded; no post-hoc addition or tuning hidden in exploratory code.

Results are reported on all frozen folds with paired comparisons and uncertainty. Failed,
blocked, invalid or negative outcomes are preserved honestly; they are not rewritten to
show success. Confirmation is separate and only after explicit authorization for a locked
candidate; repeated reuse of development folds cannot replace independent confirmation.
After the single authorized confirmation campaign (M9.4B), no further independent
confirmation evidence exists. Public leaderboard observations are supplementary external
evidence only and never tuning targets.

## 5. Research versus production release separation

Research work uses the frozen 974-patient M3 registry development partition (515 events,
459 censored; 15 repeated outer folds from seeds 2027/2028/2029 × 5 outer folds) with
fold-local preprocessing and model fitting. Exploration, feature selection, hyperparameter
choice, calibration, representation learning and ensemble-weight estimation occur strictly
inside outer-training (and inner-training where applicable) partitions.

Production release work is separately authorized, uses the explicitly documented training
population (for example complete 1,146-patient registry data for accepted K04.1a/K05
release fits), and never feeds back as independent validation. Accepted production
architectures K04.1a and K05 are immutable once released; new releases require new
authorization and versioned configuration. Scientific conclusions from development
research are not automatically promoted to production.

## 6. Data access, partitions and privacy

- Raw competition files are the 19 tracked CSVs under `data/`; their hashes must remain
  unchanged unless a future explicitly authorized data update exists (none is currently
  authorized). Never commit derived patient-level data, identifiers, OOF predictions, fitted
  models, checkpoints, private artifacts or prediction outputs.
- Keep patient-level artifacts only under ignored local paths; committed reports are
  aggregate-only with no patient identifiers, row-level outcomes or prediction arrays.
- Predictors must never include `USUBJID`, ID hashes, row order, file path, split membership,
  `STUDYTYPE`, `PROGRESS` or `PROGRESSDAY`. Study type is routing/diagnostic metadata only.
- The 172-patient confirmation partition was consumed in M9.4B. Its private artifacts are
  verified hash-only; never parse or use its outcomes. It is not an independent holdout for
  later full-data release fits.
- Privacy prohibitions include de-identification attempts, external patient linkage,
  masked-code identity reconstruction, manual test labeling, hidden outcome inference and
  infrastructure exploitation. Masked categories without documented competition meaning
  remain opaque. Documented semantics in `docs/DATA_SCHEMA.md` and the M12A.1 semantic
  erratum are authoritative for CTCAE Grade >=3 observation-window toxicity aggregates and
  RADIOLOC categories; do not map METALOC, RECSTATUS, PriorMED/MedDRA/ATC identities.

## 7. Temporal eligibility

All subjects belong to the Day-99 risk set (`PROGRESSDAY > 99`). Predictors must be
available inclusively through Day 99; negative days may represent legitimate prior
history. Never use post-Day-99 measurements, future starts, future-dated treatment effects
or outcome-derived features. The fail-closed temporal validator rejects explicit future
prior starts/ends and invalid Day-100/blank longitudinal records before aggregation.

M25R.2 defined versioned PriorMED eligibility policies: P0 historical reproduction; P1
explicit-future guard with exact development parity (recommended minimum mandatory future
guard); P2 conservative provenance masking of linked response/reason unless finite
start <= end <= 99 (preferred policy for future release design when linked-field timing is
inadequate); P3 complete linked exclusion alternative. P2 and P3 were conditional
non-inferior on development only; no automatic deployment or retrospective K05 change is
authorized. The separately Owner-authorized K06 T02 production release uses the accepted
P3 complete linked-field exclusion on the complete 1,146-patient population and rejects
explicit future starts and future linked ends, masks endpoints >99 before aggregation and
excludes all four linked response/reason features; P1 remains the minimum mandatory future
guard for other future release designs. Residual ambiguity about official as-of semantics
for blank dates and linked fields remains documented for Architect/Owner review.

## 8. External data acquisition, licensing and confidential competition strategy

ADR-060 and ADR-061 govern external assets. Any external dataset or pretrained model needs
documented public availability/eligibility, license compatibility with competition and
internal business use, provenance, overlap/leakage assessment, independence and Owner
approval before acquisition or integration. Absence of explicit prohibition is not
permission where licensing/access is ambiguous. Do not accept licenses/agreements for the
Owner, bypass controlled access, redistribute restricted data or contact providers or
organizers without prior Owner approval. Never post candidate datasets, shortlists,
integration plans, findings or competitive hypotheses on public Kaggle forums or other
public channels; do not ask dataset-specific authorization in public discussions. Keep
eligibility evidence and research implementation private.

Clear eligibility under published rules and public terms may be proposed for acquisition
without unnecessary individualized public organizer authorization, but external
patient-level acquisition/integration still requires separate Architect review and Owner
milestone authorization. Past assessments (E01–E13 and M12C/M14A/M17A findings) remain in
reports; no new acquisition or provider contact is authorized by this governance update.

## 9. Scientific validation and metric contract

The official metric implementation and oracle checks are in `src/novartis_pfs/validation/metric.py`;
documented conventions and frozen partitions are in `docs/VALIDATION.md`, `configs/m3_validation.json`,
`reports/m3_fold_manifest.json` and `reports/m3_robustness_protocol.json`. Combined scoring
requires both study strata with comparable pairs and fails explicitly otherwise; local
results are registry-only and never renamed official combined/trial scores. Within-study
ordering is invariant to strictly increasing transformations; tied predictions contribute
0.5; event/event equal-time ties are excluded and event/censor equal-time pairs are
comparable with the censored observation treated as longer survival.

Preprocessing and all data-dependent choices must be fresh per fold and fit only on the
respective training partition. Validate row-order invariance, deterministic reruns,
dynamic inference cohort sizes, missing/empty tables, exact ID alignment, finite numeric
non-Boolean/non-complex predictions, target signs and absence of leakage. Robustness
stresses are outcome-independent registry proxies; they do not estimate trial performance.
Report paired patient-level bootstrap (`B=2000`, seed `3201`, fixed OOF, common weights)
with the limitations that frequencies are not posterior probabilities and intervals
including zero do not establish superiority.

## 10. Runtime governance and Kaggle Native Runtime First

The permanent **Kaggle Native Runtime First Policy** (ADR-057, ADR-058) supersedes earlier
version-matching instructions. Preserve Kaggle preinstalled native libraries; never modify
or reinstall them to force compatibility unless explicitly Owner-authorized. Leave Kaggle
Install dependencies completely empty when native libraries satisfy functionality; no
runtime pip/uv/conda installation, custom wheelhouse or overlay. Discover the actual
native runtime (Python version, installed distributions, imported module versions and
paths), match it against the versioned validated registry
`configs/kaggle_native_runtime_profile_registry.json`, and run required API/backend probes.
Unsupported, missing, mismatched or ambiguous profiles fail before training with actionable
diagnostics and request Architect review. The registry contains the accepted K04.1 and
K04.1a profiles; local CPU environments are preserved separately and adapted to Kaggle,
never vice versa.

M32A policy clarification (ADR-107) keeps POLICY A permanent and records conditional
interpretations: optional compatible dependencies under POLICY B require scientific
justification, native-runtime compatibility without modifying/shadowing base libraries,
legal/competition eligibility, offline pinned provenance, independent testing and explicit
Owner authorization; POLICY C prefers CPU with GPU only conditionally documented,
scientifically justified and explicitly authorized; external pretrained models under
POLICY D require exact artifact identity (filename/repository/revision/size/SHA-256),
license and competition eligibility, access conditions, offline availability, runtime
dependencies, pretraining-data provenance, privacy, reproducibility and redistribution
review. No model asset or dependency was authorized or installed by M32A; details are in
`reports/m32a_governance_policy_reassessment.md`.

M32B records the Owner-observed Kaggle native runtime as an additive versioned companion
`configs/kaggle_native_runtime_owner_observations.json` with classification
`OWNER_OBSERVED_IMPORT_COMPATIBILITY` (Python 3.13.18, CatBoost 1.2.10, LightGBM 4.6.0,
XGBoost 3.4.1, sklearn 1.6.1, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, torch 2.11.0+cpu,
CUDA unavailable; import checks pass; tabpfn/tabicl/survivalpfn missing; Install dependencies
empty). The historical `configs/kaggle_native_runtime_profile_registry.json` remains
byte-identical and existing compatibility requirements are not weakened; independent
numerical compatibility/deployment parity is NOT established by import checks and requires
future verification under explicit authorization.

## 11. Notebook generation, readability and release registry

Permanent K01.2-style requirements apply to every current/future notebook: plain
human-readable Python cells organized into ordinary executable cells; no Base64/compressed
source, embedded ZIP/modules, runtime reconstruction, `exec()` dynamic source execution,
obfuscation or runtime local-project imports. Generated notebooks export exact authoritative
local source definitions verbatim with inspectable provenance, no stored outputs/execution
counts, no runtime install commands, no external checkpoints/network and no patient data.
Default competition root is `/kaggle/input/competitions/novartis-breastcancer`; local
overrides are for local verification only. Internet access is prohibited on Kaggle.

Notebook locations and categories are governed by `configs/notebook_release_registry.json`:
historical submission notebooks K01–K04.1a under `notebooks/`, research notebooks under
`notebooks/research/`, the current experimental competitive release K06 at
`notebooks/releases/k06_treatment_neutral_ensemble.ipynb`, immutable historical
experimental calibration K05 at
`notebooks/releases/k05_enhanced_three_family_ensemble.ipynb`, and the untracked
third-party reference at `other/day-99-a-second-opinion-beyond-0-73.ipynb` as reference
only (never executed/adopted). K06 is not automatically promoted or clinically validated;
K05 is preserved as immutable historical experimental calibration; K03/K04.1a remain
immutable reference deployment solutions. The legacy
`configs/release_notebook_inventory.json` is preserved as M25B.1 historical evidence; the
new registry is the live authoritative inventory and maintains compatibility with K05
exact identity (SHA-256
`d73237c883c1233f4fb5fc80daaff5d958c4dac6c523a28c89cd9c87a5976a45`, 608,894 bytes) and
K06 exact identity. Owner manual Kaggle execution is required for all notebook submissions.
Every tracked notebook must be registered with exact category, version, hash, size,
configuration/provenance/authorization/runtime evidence where required; duplicates,
missing files, unexpected/unknown notebooks, relocation, traversal, symlink bypass or
provenance mismatch fail loudly. New releases are added only through versioned registry
review tied to explicit release evidence; wildcard acceptance is prohibited.

## 12. Historical artifact protection and migration mechanism

Historical scientific evidence is immutable. Do not rewrite historical configs, reports,
notebooks, raw CSVs, M3 artifacts, confirmation evidence, M25R/M25R.2 evidence or
third-party reference bytes to accommodate later work. Historical milestone verifiers
retain their snapshot manifests. Some historical verifiers also contain engineering source
and documentation hash locks that must be separated from live evolution: M25R.3 therefore
introduced versioned exact migration entries in `configs/m25r_3_historical_migration.json`.
For each migrated file the entry records old SHA-256 (verified recoverable from the pinned
Git checkpoint `12961eab33c3e03a5dece59d91950e1f9dab9ade`), new SHA-256 verified against
the live file, category, rationale and migration record. Historical manifests themselves
remain unchanged. Verification helpers accept only exact old->new matches with recoverable
old bytes; any unregistered modification fails. This makes historical snapshot
verification and live release verification separate independently enforced concepts:
M17A validates its immutable 10-notebook historical snapshot separately from the live
release registry, so later legitimate K05 exists without invalidating M17A science while
unauthorized future notebooks fail live validation.

## 13. Git publication workflow and artifact hygiene

Work on the existing branch, never rewrite shared history or force-push. No secrets,
tokens, virtual environments, caches, binary artifacts, unapproved models/datasets,
patient-level files or `submission.csv` in commits. Review staged diff, run whitespace
checks and privacy scan. Commit scoped authorized changes and push normally to the existing
private `origin/master`. Verify clean tree and remote sync. Stop after the milestone.

## 14. Error handling, escalation and governance evolution

Fail loudly with actionable messages; never silently fall back, suppress verification
errors, skip tests, remove assertions, disable checks, temporarily hide files, shadow Git,
or use pytest-specific production branches. Where requirements conflict, record provenance
and check for a later controlling ADR/Owner decision; unresolved material conflicts are
escalated to the Architect/Owner rather than guessed. Governance changes require a
versioned ADR, explicit supersession links, updated automated governance checks, traceable
mapping in `reports/m25r_3_governance_inventory.json` and
`reports/m25r_3_governance_traceability.csv`, and preservation of archived previous
instructions. Maintenance keeps root `AGENTS.md` between 12,000 and 20,000 UTF-8 bytes
(hard maximum 25,000; warning above 20,000), self-contained for safety/authority,
reference-based for detail and free of historical logs or obsolete operational commands.

## 15. Current state and next proposed work (informational)

See the top block of `docs/STATUS.md` for accepted milestones, metrics, regression status
and authorization boundaries. K06 — Treatment-Neutral T02 Full-Data Production Refit and
Native Kaggle Experimental Submission is complete locally with status
`K06_READY_FOR_MANUAL_KAGGLE_EXECUTION` pending Architect review and Owner manual Kaggle
execution; no M30/K07, automatic promotion, routing or Kaggle submission is authorized.

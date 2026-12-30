# AGENTS.md — Operational governance contract

Governance-Version: `m25r3-1` | Effective: 2026-12-28 | Scope: entire repository
This is the compact, self-contained operational contract for all coding agents. Detailed
policy is in [`docs/GOVERNANCE.md`](docs/GOVERNANCE.md); navigation is in
[`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md); current state is at the top of
[`docs/STATUS.md`](docs/STATUS.md). The pre-M25R.3 text is preserved byte-for-byte as
historical reference only at [`docs/governance/archive/AGENTS_pre_M25R_3.md`](docs/governance/archive/AGENTS_pre_M25R_3.md)
(see its index); never treat archived text as active instructions.

## 1. Project identity and competition objective
Build an original, reproducible, competition-compliant solution for the Kaggle Novartis
Breast Cancer Progression Prediction competition. Predict progression risk conditional on
remaining in the Day-99 landmark risk set. Maximize the official domain-stratified Harrell
C-index while preventing leakage, overfitting and unsupported clinical claims.

## 2. Roles and responsibilities
- **Project Owner:** approves milestones, submission campaigns, data-access scope, resource
  changes and release authorization; manually executes/submits Kaggle notebooks.
- **Architect:** sets research strategy, specifications, acceptance criteria and reviews
  evidence via the private Git repository; read-only except review artifacts.
- **Executor:** implements locally, runs authorized tests/experiments, records aggregate
  evidence, checkpoints, commits and pushes authorized artifacts.

Follow the active authorized milestone and this contract. Competition rules and authorized
data-access scope take precedence. Do not expand scope or start a new scientific campaign.

## 3. Authorization and milestone boundaries
Work only inside the explicit milestone authorization. Any unlisted capability, scientific
direction, data acquisition, release action or resource expansion requires new explicit
Owner authorization after Architect review. New scientific milestones, confirmation access,
full-data production refits, notebook generation, Kaggle execution and submissions require
the applicable Owner authorization after Architect review. Current milestone status and
authorization boundaries are recorded in docs/STATUS.md; never hardcode future milestone
numbers or stale milestone-specific authorization statements into this permanent contract.

## 4. Authoritative documentation index
- Operational contract and precedence: this file.
- Detailed governance: [`docs/GOVERNANCE.md`](docs/GOVERNANCE.md).
- Navigation and task reading paths: [`docs/PROJECT_MAP.md`](docs/PROJECT_MAP.md).
- Current project state: [`docs/STATUS.md`](docs/STATUS.md).
- Technical architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).
- Validation and metric contract: [`docs/VALIDATION.md`](docs/VALIDATION.md).
- Decisions and ADRs: [`docs/DECISIONS.md`](docs/DECISIONS.md).
- Experiment records: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md); roadmap:
  [`docs/ROADMAP.md`](docs/ROADMAP.md).
- Data/schema and competition: [`docs/DATA_SCHEMA.md`](docs/DATA_SCHEMA.md),
  [`docs/COMPETITION.md`](docs/COMPETITION.md).
- Release registry: [`configs/notebook_release_registry.json`](configs/notebook_release_registry.json).
- Historical governance archive (not active): [`docs/governance/archive/INDEX.md`](docs/governance/archive/INDEX.md).

## 5. Mandatory startup workflow
1. Inspect Git HEAD, branch, private origin remote, working tree and the active milestone.
2. Read this file completely, the current-state block at the top of `docs/STATUS.md`, and
   the task-specific reading path in `docs/PROJECT_MAP.md` before editing.
3. Verify frozen partitions, protected evidence and existing tests before changing code.
4. Record planned changes, verification commands and stop conditions; never overwrite
   unrelated user work.
5. Run focused tests, then the full authorized local regression suite, then verify
   protected evidence and privacy before committing.

## 6. Development and validation partition restrictions
The frozen M3 registry development partition has **974 patients (515 events, 459
censored)** and **15 repeated outer folds** (5 folds × seeds 2027/2028/2029) from
`configs/m3_validation.json` and `reports/m3_fold_manifest.json`. All research fitting,
preprocessing, selection, calibration and stress evaluation must use only outer-training
data inside these frozen folds. Never use USUBJID, row order, file paths, split membership,
PROGRESS, PROGRESSDAY or STUDYTYPE as predictors. Data-dependent preprocessing must be
fresh and fit only on the respective training partition.

## 7. Confirmation partition consumed status
The 172-patient confirmation partition was consumed once in authorized M9.4B. No further
independent confirmation access, rescoring, inspection or selection using its outcomes is
authorized. M9.4B private artifacts are verified hash-only; never parse or republish
patient-level contents. Later full-data release refits (K04.1a/K05) are not independent
validation of confirmation performance.

## 8. Day-99 temporal eligibility
All subjects are in the Day-99 risk set (PROGRESSDAY > 99). Predictors must be available
by Day 99 inclusive; prior history may have negative days. Never use post-Day-99 values,
future start dates or outcome information. K05 and K05-derived feature construction must
apply the fail-closed temporal validator and the accepted M25R.2 versioned PriorMED
eligibility rules: reject explicit future starts and linked future ends; for future release
design use P1 as the minimum mandatory guard and P2 as the preferred conservative policy
when linked-field timing provenance is inadequate, with P3 a conservative alternative. P2
and P3 are conditional non-inferior only; no automatic deployment or retrospective K05
change is authorized.

## 9. Competition metric and risk direction
Official score = `0.5 * C_trial + 0.5 * C_registry`, using
`lifelines.utils.concordance_index(PROGRESSDAY, -prediction, PROGRESS)` separately per
study; studies are never pooled. Higher prediction means earlier progression risk. Output
`submission.csv` must be UTF-8 with exact header `USUBJID,prediction`, one finite numeric
non-Boolean/non-complex value per test patient, exact string IDs, no duplicates, extras or
missing IDs. Empty/invalid output fails loudly.

## 10. Registry versus trial interpretation
Only registry outcomes exist locally. Registry CV, stresses, pseudo-domains and subgroup
analyses are registry evidence only; never call them official combined or trial scores.
Trial outcome validation is unavailable. Public leaderboard feedback (for example
Owner-reported K05 0.70) is supplementary external evidence only and never a tuning oracle.
Current principal scientific uncertainty is registry-to-trial transportability.

## 11. Data privacy and masked-code restrictions
Keep raw competition data, patient-level derived artifacts, predictions and identifiers
inside the Owner-approved local environment and existing private repository. Never commit
raw data (except the existing 19 tracked CSVs unchanged), patient IDs or patient-level
predictions in reports; use aggregate-only outputs. Reports must contain no patient IDs. Never attempt patient
de-identification, external linkage, masking reversal, identity inference, test-label
reconstruction or infrastructure exploitation. Masked codes are opaque: only documented
competition semantics may be used (for example CTCCOUNT/CTCSOC/CTCHLG as observation-window
CTCAE Grade >=3 aggregates, RADIOLOC documented categories); never infer identities for
METALOC, RECSTATUS, PriorMED/MedDRA/ATC slots or others. The M12A.1 semantic corrections
remain authoritative.

## 12. External data eligibility and confidentiality
External data/models require license/competition-use/independence/privacy clearance,
Architect review and explicit Owner authorization before acquisition or use. Never accept
data-use agreements for the Owner, bypass controlled access, contact providers/organizers
or disclose candidate datasets, shortlists, strategies, findings or hypotheses on public
forums. Absence of prohibition is not permission when licensing/access is ambiguous; clear
eligibility under published rules and public license does not waive the separate
acquisition/integration milestone authorization. ADR-060 remains in force.

## 13. CPU-only current operational policy
The current Owner authorization is CPU-only for local work: no GPU/CUDA/Torch/TensorFlow
execution, dependency installation, external patient data, leaderboard probing, hidden-test
or confirmation access, full-data research refitting, new production notebooks or Kaggle
submission without a new explicit authorization. This is a current operational preference,
not a permanent ban on GPU-capable architectures; permanent governance still requires
configurable CPU/GPU backends and Kaggle-native compatibility for authorized campaigns.

## 14. Kaggle Native Runtime First Policy
The permanent **Kaggle Native Runtime First Policy** (ADR-057, ADR-058) **supersedes** earlier
instructions requiring Kaggle to replicate local package versions or modify Kaggle base
libraries. Prefer and preserve Kaggle **preinstalled** native libraries.
**Never modify Kaggle base libraries to force compatibility** and never replace or reinstall native NumPy,
pandas, SciPy, scikit-learn or PyTorch without explicit Owner authorization.
Leave Kaggle Install dependencies completely empty when native libraries suffice; never use runtime pip
installers, custom wheelhouses or overlays. Discover the actual native runtime (Python,
distribution metadata, imported module versions/API probes) and match it against the
independently validated versioned registry `configs/kaggle_native_runtime_profile_registry.json`.
This is a registry-based compatibility policy. Unknown, missing, mismatched or ambiguous
profiles, unsupported profiles and failing native APIs must fail before training with
actionable diagnostics and request Architect review. K04.1 and K04.1a runtime alignment
evidence and profiles remain immutable. Kaggle internet is prohibited; default data root
is `/kaggle/input/competitions/novartis-breastcancer`, with local overrides only for local
verification.

## 15. Notebook readability and deterministic generation
All current and future Kaggle notebooks must contain human-readable Python source code organized into ordinary executable notebook cells.
Prohibited mechanisms: Base64-encoded source code; Compressed source-code payloads;
Embedded ZIP archives containing Python modules; Runtime extraction or reconstruction of project modules;
Dynamic execution of source-code strings through exec() or equivalent;
Obfuscated Python code; Runtime imports from the local project repository. Notebooks are
generated deterministically from the authoritative local code closure with inspectable
provenance, no stored outputs/execution counts, no runtime dependency installation, no
external checkpoints/network, and must import required third-party libraries directly.
K01.1 environment rules remain: Internet access is prohibited; the default competition
root is `/kaggle/input/competitions/novartis-breastcancer`; dependencies are configured via
Kaggle "Install dependencies" when needed; custom wheelhouses and offline wheel bundles are unnecessary;
no runtime pip installation commands; import required third-party libraries directly
without separate dependency diagnostics/version mismatch warnings. Current release layout:
historical root notebooks (`notebooks/k01..k04.1a`) are frozen; research notebooks live in
`notebooks/research/`; new release notebooks use `notebooks/releases/`. This release-directory
policy was established in M25B.1 (ADR-090). K06 lives at
`notebooks/releases/k06_treatment_neutral_ensemble.ipynb` and is the current experimental
competitive release (accepted T02 architecture, not automatically promoted); K05 at
`notebooks/releases/k05_enhanced_three_family_ensemble.ipynb` is preserved unchanged as an
immutable historical experimental calibration release. K03/K04.1a remain immutable reference deployment solutions.

## 16. Historical artifact preservation
Accepted historical scientific configs, reports, notebooks, raw CSVs, M3 artifacts,
third-party reference notebooks and prior evidence hashes are immutable unless an
authorized migration record explicitly separates historical snapshot verification from
live verification. Never rewrite historical evidence to accommodate new work. Historical
milestone verification validates its immutable snapshot; live release governance validates
the current tree against `configs/notebook_release_registry.json`. Every tracked notebook
must be registered, exact path/hash/size/category/provenance/status/runtime must match,
and unknown, relocated, symlinked, duplicate or tampered notebooks fail. Explicit
historical verification migrations are recorded in
`configs/m25r_3_historical_migration.json` with old/new SHA-256 and Git snapshot recovery;
no wildcard acceptance is allowed. Historical notebooks K01–K04.1a remain byte-identical;
the third-party reference `other/day-99-a-second-opinion-beyond-0-73.ipynb` remains
reference-only and must not be executed or adopted.

## 17. Experiment reproducibility and candidate locking
Predefine hypothesis, candidate ID, parent checkpoint, fixed folds, configuration, metric,
robustness guardrails, budget and acceptance criteria before execution. Lock panels and
thresholds before results; no post-result threshold weakening. All candidate definitions,
seeds, fold identities, preprocessing provenance, timings and memory must be reproducible.
Failure, invalid metrics, leakage, regression beyond guardrails, GPU target breaches or
unacceptable cost triggers stop/rollback rather than promotion. Do not silently weaken
scientific bars; report negative and inconclusive results honestly. Named historical
changes (M12A, M12A.1, M12B, M12C, M13, M14A, M14B, M15, M16, M16.1, M16.2, M17A, M18,
M18D, M19, M19R, M20, M20.1, M21, M21.1, M21.1a, M21.2, M22, M22.1, M23, M23.1, M23.1a,
M24A, M24B, M24B.1, M25A, M25B, M25R, M25R.2) remain documented in reports and ADRs.

## 18. Scientific evidence and uncertainty reporting
Report aggregate metrics with units, provenance, fold detail, comparable-pair counts,
paired deltas and uncertainty; distinguish exploratory from locked confirmation evidence.
Bootstrap frequencies are descriptive, not posterior probabilities; intervals including
zero do not establish significance or superiority. Cross-report numerical evidence consistency (delta, aggregation,
scenario, bootstrap, route and Markdown/CSV identities) must be verified by the reusable
verifier before commit (ADR-104). Preserve honest limitations (repeated
fold dependence, selection optimism, documentation-driven signals, registry-to-trial
transportability, missing-modality effects). No causal or clinical claims. Distinguish
clean ranking from hypothetical stress scenarios and registry proxies from trial outcomes.

## 19. Regression requirements
Maintain tests for official metric/tie/direction conventions, partition isolation,
training-only preprocessing, temporal eligibility, deterministic reruns, dynamic cohort
sizes, missing/empty tables, exact ID/submission contract, protected hashes, privacy,
release registry strictness and governance. Required: zero failures and zero unauthorized skips. Both M17A historical notebook snapshot tests must pass with historical snapshot
verification separated from live release validation. Run focused tests plus the full
authorized local suite and a dedicated governance verification command before completion.

## 20. Git and private publication workflow
Work on the current branch and never rewrite shared history or force-push. Review diffs,
stage only authorized files, run whitespace checks, verify protected evidence and privacy,
commit with a descriptive milestone message, push normally to the existing private origin
`master`, and confirm clean working tree and remote synchronization. No secrets, virtual
environments, caches, binary artifacts, raw data, patient-level artifacts or unapproved
models in commits. Repository-root `submission.csv` must remain absent unless an
authorized local-only ignored output is explicitly requested.

## 21. Stop conditions and escalation
Stop and escalate to Architect/Owner with exact conflict, commands/errors, affected
files, observed behavior and minimal options when: authorization is ambiguous; two binding
requirements conflict without clear precedence; confirmation/hidden/test outcomes would be
opened; historical scientific preservation would be violated; data/licensing/privacy is
unresolved; a protected-evidence failure cannot be fixed without unauthorized change; or
three consecutive attempts fail/stall. Do not bypass gates, skip tests, suppress errors,
remove assertions, hide files or weaken checks. Stop after the authorized milestone until
review and next authorization.

## 22. Required mission completion report
Every milestone report must state: status (`COMPLETE`, `PARTIAL`, `BLOCKED`, `FAILED`, plus
authorized milestone status token), scope completed versus not done, changed files,
exact commands and pass/fail/skip counts, measured durations and peak RSS with units,
evidence paths and SHA-256, validation limitations, protected-evidence and privacy results,
Git starting/final SHA, commit/push status, unresolved risks and recommended next step.
Do not claim success while any mandatory condition is unresolved. For M25R.3 record all 20
onboarding answers and instruction-budget simulation without claiming external-agent
startup validation beyond the local simulation.

## 23. Documentation maintenance rules
Keep this file compact (target 12,000–20,000 UTF-8 bytes, hard maximum 25,000; warning
above 20,000), self-contained for safety/authority/integrity, and free of full milestone
archives, candidate tables, large checksum inventories, repeated ADR text or obsolete
instructions. Put current state near the top of `docs/STATUS.md`, detailed policy in
`docs/GOVERNANCE.md`, navigation in `docs/PROJECT_MAP.md`, decisions in `docs/DECISIONS.md`,
validation details in `docs/VALIDATION.md`, architecture in `docs/ARCHITECTURE.md` and
future direction in `docs/ROADMAP.md`. New governance changes require a versioned ADR,
migration traceability entry and automated size/link/archive/registry test updates.
Doc conflicts are resolved by explicit supersession references, never by silent rewriting.

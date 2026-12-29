# M26X.1 — Independent M26X Audit Preservation and Private Publication Record

**Status:** `M26X_1_AUDIT_PUBLISHED_AND_GOVERNANCE_VERIFIED` (engineering publication record; final commit SHA recorded in the Executor completion report and `docs/STATUS.md`)
**Scope:** Owner-authorized, narrowly scoped engineering migration only. No scientific research, model training, additional patient-data diagnostics, changes to Claude's findings, BIRS implementation, M27 work, notebook generation, Kaggle execution or submission was performed.

## 1. Preserved independent M26X evidence

- Reviewer: Claude Code (independent external scientific review, M26X).
- Starting Git checkpoint: `1e619bcdaa8fe322e160eb54a17885f44cfcbf02` (branch `master`, private origin).
- Original untracked M26X files inventoried and hashed before any tracked-file modification: **37 files** (15 `.md`, 12 `.py`, 8 `.json`, 1 `.csv`, 1 `.sha256`), **456,537 bytes** total.
- All 37 files were preserved byte-for-byte at their original locations; no M26X file was edited, regenerated, renamed, normalized, relocated or deleted.
- Independent private backup created at `/tmp/opencode/m26x_private_backup_1e619bc/` outside the Git working tree; verified against all 37 SHA-256 values and sizes independently.
- Frozen Phase I SHA-256: `a6e0097019c578a5f1c9556b900215019c0cea08afdf69e0c4b94797a59781ca` (`reports/m26x/01_independent_first_principles.md`), matching the sidecar `reports/m26x/01_independent_first_principles.sha256`.
- Principal independent review report: `reports/M26X_independent_grand_challenge_review.md`, full SHA-256 `284a08f6805f499a8407f6d7c003a8b4c2dc28725138dbdde00efde6340059ae` (matches abbreviated `284a08f6...59ae`), 10,769 bytes.
- Recommended next experiment: `reports/m26x/RECOMMENDED_NEXT_EXPERIMENT.md`, SHA-256 `11716046e25e32ca08282a7214836ec1577afb312ecbbeb87929e25ab814ce7a`, 18,884 bytes.
- Claude's scientific conclusions remain Claude's independent review (`M26X_COMPLETE_MATERIAL_CORRECTION_REQUIRED`); they are preserved for Architect review and are not adopted or certified by this engineering publication. BIRS and M27 are not authorized.

## 2. Authoritative exact-path authorization manifest

- Manifest: `docs/governance/m26x_authorized_artifacts.json` (SHA-256 `6fa6b505889d59c0b64b5c01d340196b7c796f3b36bbb7605585bb6bb4a29f88`).
- Schema: `m26x-authorized-artifacts-v1`; audit identifier `M26X`; starting Git SHA `1e619bcdaa8fe322e160eb54a17885f44cfcbf02`; expected artifact count `37`.
- Contains exact approved relative paths, per-file SHA-256, byte sizes and categories, frozen Phase I hash, principal report hash, recommended experiment hash and explicit Owner authorization scope.
- Explicitly authorizes only the single legitimate aggregate CSV `reports/m26x/03_historical_experiment_reassessment.csv`.
- Exact-path registration is enforced rather than broad M26X prefix/wildcard acceptance; unknown additional files, unregistered CSVs, binaries, notebooks, path traversal and symlink bypasses are rejected.

## 3. Engineering verifier: `src/novartis_pfs/governance/m26x_artifacts.py`

New pure-stdlib governance module (SHA-256 `3b750d240d6d3f8aa3e1cdb36c2e77c7cc5335bbec56227ed2e1f7cd50ab8e06`) implementing:
- strict manifest schema/count/path/category/suffix/hash validation;
- exact registered-path verification of all 37 files (size + SHA-256);
- rejection of missing, modified, extra/unexpected, symlinked, traversal, binary or notebook artifacts;
- frozen checksum sidecar content check;
- exact registered aggregate CSV allowlisting;
- authorization-path sets returned only when integrity verifies;
- compatibility with both untracked pre-publication and tracked post-publication trees.

## 4. Baseline failure reproduction and root cause

Commands before any tracked-file modification:
```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_governance_migration.py::test_working_tree_changes_against_starting_checkpoint_are_authorized_only \
  tests/test_m25r_2_evidence.py::test_runtime_candidate_csv_protected_evidence_and_markdown
```
Baseline result: **2 failed** (reproduced independently).
- `test_governance_migration.py::test_working_tree_changes_against_starting_checkpoint_are_authorized_only`: rejected the 37 M26X paths as unauthorized because `reports/m26x/...` and `reports/M26X_independent_grand_challenge_review.md` do not match existing M26 allowed prefixes `reports/m26_` / `reports/M26_`.
- `test_m25r_2_evidence.py::test_runtime_candidate_csv_protected_evidence_and_markdown`: failed through `novartis_pfs.m25r_2.protection.verify_protected_evidence`, which listed the 37 M26X files as `prohibited_untracked_files` because they were outside the historical/M26 allowlists and CSV allowlist.

## 5. Exact engineering modifications and rationale

All intentionally modified engineering verification files (old SHA-256 from `1e619bc...` -> new SHA-256; rationale):

| Path | Old SHA-256 | New SHA-256 | Rationale |
|---|---|---|---|
| `src/novartis_pfs/m25r_2/protection.py` | `925b6d8fb70ae48a34ee678d3b1316983ae565bf0b8b0be229568b8d7c620131` | `d0af99956805df2a61af565984dc08cdba4178047f336634c719069bc6fb8ffa` | Integrate exact registered M26X paths and exact registered aggregate CSV only when manifest integrity verifies; preserve all historical protections; fail closed if M26X integrity fails. Migration ledger entry updated accordingly. |
| `scripts/verify_project_governance.py` | `759f51343c2018844488b82bf4d072ca22072778c56cdb17a5a76ce496d42cce` | `b7384ccd0508a512538f52aa406577979c09f7ff1f3f432c171b3fe39a76d49e` | Add M26X exact-artifact verification failure condition and report summary fields (37/37, manifest/phase/principal hashes). |
| `tests/test_governance_migration.py` | `b776e0ceb3be48bc666c3328aa92e3dbcfd230adcf210ae8bf13fb96d5f1fb4d` | `84358ef0ef6a045aeb295b894416c36f81ebe961b822780cdabbcc9acca58cbb` | Ensure working-tree governance test accepts only exact manifest-registered M26X paths (not broad prefixes), verifies M26X status PASS 37/37 before accepting them, and preserves all other changed-path restrictions. |
| `tests/test_m26_evidence.py` | `208eaaf5b83fe55244efe2482cebf9df92c978dfac43a1801298d5727deb4d6a` | `bfb466feb33dab4dbcaa6345951ef181dc2368a6268df22b88c3591b9d02d93c` | Replace the M26 exact AGENTS byte assertion with the compact-governance range and assert removal of the stale M26 sentence after the authorized AGENTS section 3 durability correction. |
| `AGENTS.md` | `fb97e0038906645b416809334984a5dcaa1502ad8224009f30046bdb7d6de784` | `28b1384e9c21f44f8a4634c6086389a047a6c4f55c64c36dca15674c144f4c12` | Replace stale M26-specific authorization sentence (F-16) with durable authorization rule; current milestone status belongs in `docs/STATUS.md`; 18,184 bytes (within 12,000–20,000 target). |
| `configs/m25r_3_historical_migration.json` | `b21364a35ec192afde33de76164e7b3149eae25e359553bf5da40fba941dbb0e` | `5e35cc5f32a95e3727c6e02117f046f24f07f6a804a76bb8ab4c3fdd08e2d000` | Update existing exact migration entry for `src/novartis_pfs/m25r_2/protection.py` new SHA-256 and rationale; old pre-M25R.3 bytes remain recoverable from pinned checkpoint `12961eab...`; 22 entries and categories unchanged. |
| `docs/STATUS.md` | `81cebb3c755e873f10a61f00a46b6670f2ac2fa7061e890b8a9177c788e9ff4d` | `ab1fb9a8a2be781328a7cd25148056bd89822082ddbc5fc5b4836d5b4e67e64b` | Current-state record: M26 complete with `M26_NEGATIVE_OR_INCONCLUSIVE_RESULT`; M26X independent review completed; M26X.1 publication authorized/executed; M26X recommendations pending Architect review; no BIRS/M27/additional scientific work authorized. |
| `docs/DECISIONS.md` | `9a9b58f308e21be4a9a741aac0331a521b390205a14df3ac295a41e9e3f4a1b6` | `cad897c0cd5265855d037ce08d6e50bf4c0ca1598b12ac381896a5174c259358` | Add scoped ADR-095 documenting M26X.1 governance migration and preservation decision. |
| `reports/m25r_3_governance_inventory.json` | `cd79206d52e7a79f7fea8fac80e91d0e3eb0998606ce8d5528ba066878a0f86a` | `9033807c9cde070170956af7ce9700d6af0055502b5f3a849a9de596d60faf0b` | Governance report regenerated after ADR-095/inventory update; dynamic inventory 174 entries. |
| `reports/m25r_3_governance_traceability.csv` | `9b23c63dc4bf0ddbd77154490721020e33bc9b6323262e564a3c4e895a2a5b82` | `6d900447a4a24bf663872f858eb68f0eea8e3425f3f7b176ebe469ff216eabed` | Matching regenerated traceability CSV. |
| `reports/m25r_3_historical_inventory_migration.json` | `ebefacf1f23d58a0a3bc7a0eeef2e7cd7a6430641da5cde2120c45da14f570ff` | `e0b31f8babb049c11e8725f2075ff57d681a4c0787cb0f72ecfeebccb1461224` | Regenerated migration verification report after exact protected.py migration update. |
| `reports/m25r_3_instruction_budget.json` | `2b271313c49eefb4acb603ec632be401ef5ba87e78a78e0f051a83ad568adf26` | `ea9a63c96984915f2c4300fe22397cfb57042851a020ede5f067bb52910927ee` | Regenerated instruction-budget report reflecting authorized AGENTS.md wording update (18,184 bytes; all budgets fit). |
| `reports/m25r_3_protected_evidence.json` | `9d5f045cc5844fb9da5aac8feddc971a1285f3c6e33a1ff473e749eae0fb8daa` | `428c22a0ff04b8b586b1a55c040ec7b17515fdc2d12ddbfd4297da73fad98bbc` | Regenerated protected-evidence working-tree report after authorized changes. |
| `reports/m25r_3_startup_readiness.json` | `bdde5a3b793d94c046abbcaa49baae382276ec367918ce7bf0c2ee692376c38c` | `4d81f4e85b12e4162bdc2bf30ec79c2a2ee06ce29a5364fab052d8b940a0a2f4` | Regenerated onboarding readiness report after AGENTS size/wording update; 20/20 answers intact. |

New engineering files:
- `docs/governance/m26x_authorized_artifacts.json` — SHA-256 `6fa6b505889d59c0b64b5c01d340196b7c796f3b36bbb7605585bb6bb4a29f88`.
- `src/novartis_pfs/governance/m26x_artifacts.py` — SHA-256 `3b750d240d6d3f8aa3e1cdb36c2e77c7cc5335bbec56227ed2e1f7cd50ab8e06`.
- `tests/test_governance_m26x_publication.py` — SHA-256 `e07ad88841b8950281e76d6fb6558f7cf9426331d747b2bed15893e47e0d9018`.
- `docs/governance/M26X_1_publication_record.md` — this record.
- 37 original M26X files preserved unchanged (exact hashes in manifest).

No changes to M26 scientific code, reports, config or private checkpoints; no historical scientific report/config/notebook/raw data modified.

## 6. Governance migration rationale

M25R.3 separates immutable historical manifests from live verification via exact old/new SHA-256 migration entries and Git recoverability. M26 had extended only broad new-deliverable allowlists for its own namespaces; M26X uses distinct authorized locations. Rather than broadly whitelisting `reports/m26x/` prefixes or all CSVs, M26X.1 registers the exact 37 files in a versioned authoritative manifest and verifies sizes/hashes/categories/extras/symlinks at both verification entry points. The only intentionally modified historical verification source (`src/novartis_pfs/m25r_2/protection.py`) is recorded in `configs/m25r_3_historical_migration.json` with old/new SHA-256 and rationale; old bytes remain recoverable from pinned checkpoint `12961eab33c3e03a5dece59d91950e1f9dab9ade`.

## 7. Verification results

- `verify_m26x_artifacts`: **PASS**, 37/37 exact registered artifacts verified, 0 failures, 0 unexpected paths, 456,537 bytes, manifest SHA-256 `6fa6b505...`, frozen Phase I `a6e00970...81ca`, principal `284a08f6...59ae`.
- Both previously failing governance checks with all 37 M26X artifacts present: **PASS** (2/2; no deselection/skip/xfail/weakened assertion; no moving files aside).
- Focused governance/M26X/M26 tests: **31 passed, 0 failed, 0 skipped** (`tests/test_governance_m26x_publication.py`, both previously failing checks, full `test_governance_migration.py`, `test_governance_instructions.py`, M26 evidence/mathematical/isolation tests).
- Dedicated governance verification command: `.venv/bin/python scripts/verify_project_governance.py --json` → **PASS**, `all_checks_passed=true`, failures `[]`, inventory entries 174, migration 22, registered notebooks 12, onboarding 20, protected evidence PASS, M26X status PASS 37/37 verified.
- Full authorized local regression suite: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q` → **930 passed, 0 failed, 0 skipped, 0 deselected** in 328.90 s (GNU wall 5:29.40; max RSS 435,132 KiB; CPU-only).
- Focused tamper tests in isolated temp fixtures verify modification/missing/unknown-extra/unknown-CSV/binary/notebook/symlink/traversal/manifest mutations are rejected; real M26X files are never altered during tests.

## 8. Privacy and integrity

- Patient-ID scan of all 37 M26X files against 1,152 train+test IDs: **0 hits**; no patient-level predictions/outcomes or identifiers in committed M26X evidence.
- No secrets/credentials, no restricted external materials, no binaries, no notebooks; file extension inventory only `.md/.py/.json/.csv/.sha256`.
- Diagnostic scripts inspected as text only; **not executed** in M26X.1 (no new diagnostics authorized). Scripts reference only local repository data/private ignored artifacts and write aggregate output; reviewed for publication safety.
- Pre-existing missing trailing newline in 5 M26X JSON files and all original whitespace/bytes intentionally preserved; no automatic formatter applied.
- M26X files were untracked at audit; staging/commit will be verified so Git clean filters do not change bytes; each committed Git blob must match the original 37-file SHA-256 inventory.
- Historical protections remain active: 19 raw CSVs unchanged, M3 definitions unchanged, M26 scientific code/reports unchanged, all notebooks unchanged, release registry unchanged/valid (12 entries, 11 tracked), private M9.4B artifacts hash-only (never parsed), third-party reference unchanged, root `submission.csv` absent.

## 9. Remaining limitations

- M26X is an independent scientific review; this publication does not certify its scientific conclusions, power analyses or BIRS recommendation. Architect review is pending.
- No BIRS, M27, additional scientific research, model training, new patient-data diagnostics, notebook generation, Kaggle execution or submission is authorized or performed.
- The publication commit SHA and remote synchronization confirmation are recorded in the Executor final completion report; local verification preceded commit and post-commit checks are rerun before push.

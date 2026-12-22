# M1 — Local project initialization report

- Status: **COMPLETE** (awaiting Architect review and Owner authorization before M2)
- Date: 2026-12-22
- Repository: `procton/Novartis---breast_cancer_progression_prediction` (private), branch `master`
- Starting commit / origin: `d867dd14880849f6395d9b1dd07c65c138f1abc4` (`origin/master` synced at preflight)
- Scope: M1 only. No model trained, no feature engineering campaign, no EDA beyond structural inventory, no external data/model download, no Kaggle notebook generated, no leaderboard access, no competition submission.

## 1. Preflight and repository state

- Verified `AGENTS.md` and owner-supplied governance docs present locally; preserved and included in the M1 checkpoint. Execution prompt not committed.
- Existing tracked files at start: 19 CSV files under `data/` only. No source code or `.gitignore` existed.
- Preflight `git status`: only untracked governance docs/prompt; no owner code edits conflicted.
- All 19 raw files were hashed before work and after work; paths, sizes and SHA-256 values matched exactly. Raw files were never modified, relocated, regenerated or removed.
- Working tree after M1 contains only new/modified project and report files plus updated owner docs; `.venv/`, caches and `egg-info` are ignored by `.gitignore`.

## 2. Actual environment inventory

| Item | Measured value | Source / note |
|---|---|---|
| OS | Ubuntu 26.04.1 LTS (Resolute), Linux `7.0.0-48-generic` x86_64 | `uname -a`, `lsb_release -a` |
| CPU | Intel Core i7-1165G7 @ 2.80 GHz; 4 physical cores, 8 logical CPUs | `lscpu`, `nproc` = 8 |
| Memory | 14 GiB total visible (`free -h`), 4.8 GiB available at preflight; 11 GiB swap (5.9 GiB free at preflight) | `free -h` |
| Disk | 468 GiB total, 205 GiB available on `/` (54% used) | `df -h .` |
| GPU | None detected; `nvidia-smi` absent | CPU-first; no GPU requirement |
| System Python | `/usr/bin/python3` = 3.14.4 (no global pip, no pandas); `/usr/bin/python3.13` = 3.13.7 available | `python3 --version`, imports |
| Project venv | `.venv/` Python 3.13.7 created with `uv 0.12.5` | `uv venv --python /usr/bin/python3.13 .venv` |
| Direct dependencies | `numpy==2.5.5`, `pandas==3.1.2`; test extra `pytest==9.2.0` | pinned in `pyproject.toml` |
| Resolved transitive packages | `iniconfig==2.3.1`, `packaging==26.4`, `pluggy==1.7.0`, `pygments==2.21.0`, `python-dateutil==4.0.0`, `tzdata==2026.6`, `novartis-pfs==0.1.0` (editable) | `uv pip freeze --python .venv/bin/python` |
| Deferred dependency | `lifelines` not installed in M1; deferred to M3 after compatibility verification for the official metric | avoids speculative dependency in M1 |
| Runtime limits | default max 4 workers, 6 computation threads, 10 GiB memory target | `src/novartis_pfs/config.py`; env overrides `NOVARTIS_PFS_MAX_WORKERS`, `NOVARTIS_PFS_MAX_THREADS`, `NOVARTIS_PFS_MEMORY_LIMIT_GIB`; BLAS/OpenMP caps applied in CLI |

Global Python, system packages and user configuration were not changed.

## 3. Commands and measured resource evidence

All timings/peak RSS measured on the verified host with GNU `time -v` (wall clock and maximum resident set size); commands ran from repository root.

| Command | Exit | Result | Wall time | Max RSS |
|---|---:|---|---:|---:|
| `uv venv --python /usr/bin/python3.13 .venv` | 0 | `.venv` created | 0.00 s (below 0.01 s resolution) | 30,436 KiB |
| `uv pip install --python .venv/bin/python pandas numpy pytest` | 0 | 9 packages installed | 0.76 s | 61,900 KiB |
| `uv pip install --python .venv/bin/python -e ".[test]"` | 0 | `novartis-pfs==0.1.0` editable | 1.04 s | 62,052 KiB |
| Fresh-venv verification: `uv venv` + `uv pip install --python <tmp>/bin/python -e ".[test]"` + `import` + `pytest -q` | 0 | clean install reproduced; 17 passed in 1.88 s | 5.32 s total | 89,700 KiB |
| `.venv/bin/python -m pytest -q` | 0 | `17 passed in 2.92s` | 3.40 s | 99,796 KiB |
| `.venv/bin/novartis-pfs inventory --data-root data --output reports/m1_inventory.json --manifest-output reports/m1_raw_data_manifest.json` | 0 | 19/19 files, 0 errors, 5 warnings | 0.42 s | 77,840 KiB |
| `.venv/bin/novartis-pfs --version` / `.venv/bin/python -m novartis_pfs --version` | 0 | `0.1.0` | not separately timed | — |

Verified package imports: `novartis_pfs 0.1.0`, `pandas 3.1.2`, `numpy 2.5.5`, `pytest 9.2.0`.

Installation (exact tested commands):

```bash
uv venv --python /usr/bin/python3.13 .venv
uv pip install --python .venv/bin/python -e ".[test]"
```

## 4. Dataset inventory (aggregate only, no patient IDs)

Inventory artifact: `reports/m1_inventory.json` (SHA-256 `a99804c797e24ee67b421244d623cec56e7c4011e79d1cd75c212f1ca5e8b2ca`). Manifest: `reports/m1_raw_data_manifest.json` (SHA-256 `f4c61f9fb0631ff1bfaebdaceb6bfba4e1b16bf683a3bbbb6942c25f01d1edfe`).

### Main tables

| Split | Patients (unique) | Columns (expected) | STUDYTYPE counts | Target checks | Feature-day checks |
|---|---:|---:|---|---|---|
| train (`train.csv`) | 1,146 (1,146) | 295 (295) | `2`: 1,146 | `PROGRESS`: 606 events, 540 censored, 0 invalid; `PROGRESSDAY`: 1,146 finite, 0 blank, 0 non-numeric, min 100.0, max 2515.0, 0 `<=99` | `STAGEINITDAY`: 1,146 finite, min -16574.0, max -0.5, 0 `>99`, 0 non-numeric |
| test (`test.csv`, local synthetic placeholders) | 6 (6) | 293 (293) | `1`: 3, `2`: 3 | No `PROGRESS`/`PROGRESSDAY` columns present | All feature day columns within `<=99`; 0 non-numeric nonblank tokens |

Additional checks: all IDs non-empty unique strings (16-char lowercase hex format observed); test header equals train feature columns excluding `PROGRESS`/`PROGRESSDAY`; no duplicate patient IDs.

### Supplementary tables (headers exact; no orphan IDs; feature days <=99)

| Table | Train rows | Train patients | Train cols | Test rows | Test patients | Test cols | Train duplicate candidate-key extra rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| ECG | 2,324 | 930 | 9 | 6 | 5 | 9 | 13 |
| ECOG | 4,311 | 1,041 | 3 | 7 | 5 | 3 | 1 |
| PriorMED | 1,180 | 622 | 7 | 4 | 4 | 7 | 2 |
| PriorRAD | 738 | 600 | 5 | 3 | 3 | 5 | 83 |
| PriorSUR | 909 | 725 | 3 | 4 | 4 | 3 | 8 |
| QS1 | 1,336 | 889 | 5 | 6 | 4 | 5 | 0 |
| QS2 | 1,335 | 887 | 4 | 6 | 4 | 4 | 0 |
| VS | 4,632 | 1,120 | 7 | 8 | 6 | 7 | 0 |

Optional missing tokens are preserved as empty strings (never coerced to zero or imputed); full missingness and clinical/feature-support EDA is deferred to M2.

### Submission schema fixture

`sample_submission.csv`: 6 rows, header `USUBJID,prediction`, 6 unique non-empty IDs matching test IDs exactly (0 missing, 0 extra, 0 duplicates), 6/6 finite numeric predictions (`0.0` placeholders), no blank/non-numeric/non-finite values. Local six-row file is a schema fixture only, not a production patient-count invariant.

### Errors and non-blocking anomalies

- Errors: **0**.
- Warnings: **5**, all duplicate-candidate-visit-key warnings in train tables: ECG 13 extra rows on `USUBJID,ECGDAY`; ECOG 1 on `USUBJID,ECOGDAY`; PriorMED 2 on `USUBJID,PTMEDNAM,PTMEDSTARTDAY`; PriorRAD 83 on `USUBJID,RADIOSTARTDAY`; PriorSUR 8 on `USUBJID,SURGERYDAY`. Rows are preserved and not deduplicated; candidate keys are diagnostic and require M2 clinical-semantic review (for example, repeated radiation start days may reflect multiple locations/records).
- No orphan patient IDs, no `>99` feature days, no non-numeric nonblank day tokens, no invalid study types, no target leakage into test.

## 5. Raw-data SHA-256 manifest (unchanged pre/post)

All 19 files matched the pre-work hashes and sizes exactly. Machine-readable manifest: `reports/m1_raw_data_manifest.json`.

| Path | Size (bytes) | SHA-256 |
|---|---:|---|
| `data/train.csv` | 596240 | `8fce58d206ac941ffbcfe4f69ad238b66d10d3f4fc79c36039fd457dbf98ef56` |
| `data/test.csv` | 5847 | `7fc0c67c79cfb51fb8d8374fc09b0151d2ddd64b18760a6b42856a7dd5bc40c9` |
| `data/sample_submission.csv` | 145 | `9b085d6d0f69310aea4b991ed068af35467326d1171739921577c5e262bc9f4a` |
| `data/train/ECG.csv` | 100077 | `0193c52418ffa381ff161a1ee263689386eb038ccccdf65a2ce09852b1342772` |
| `data/train/ECOG.csv` | 93827 | `a20716377bd8ae813aaa6369cc09aa7032bf793400220699e6952c9a9106642e` |
| `data/train/PriorMED.csv` | 45918 | `425d19dcfef6ef94d63499460e4730479c611e77a4a20db5759b04f06b19022d` |
| `data/train/PriorRAD.csv` | 26195 | `3da4a3c61bcd38ab2fa4cebeef14728ac3642e27e0dcf5573a5abe53892a4746` |
| `data/train/PriorSUR.csv` | 24342 | `18cb2bd4e233d0ffe4e315cb0593536d5c65b86c5723374e50e9d20aea20e50b` |
| `data/train/QS1.csv` | 37944 | `789b95703a738f657231423540a9542b68e79a0b94b74db8663118aceeca083f` |
| `data/train/QS2.csv` | 33881 | `d2b7b70f413250ce87d7ea21839b1219839b3b7a0777ac28747634559c39a274` |
| `data/train/VS.csv` | 195510 | `6ac931bf1a38c4134df9349fee93f1d74fb75200600a3037aa03b05702924613` |
| `data/test/ECG.csv` | 343 | `f50fba33b2bce7285dc025b010880cc5270324beaf4d75f88288101f33f2be3b` |
| `data/test/ECOG.csv` | 173 | `7bf89f3d9583b52ce1f2a0fe885ff04fc5ed0126845e456fd130e73cd68ccf80` |
| `data/test/PriorMED.csv` | 218 | `b64d1bce996b56815aa7ab0c8fad13148afaf37583746c3efb08224c7e90e3c5` |
| `data/test/PriorRAD.csv` | 154 | `ce7367c6e8966c2339ab309bc44d2dd2bc763702c7720173b7b9f4967af5a223` |
| `data/test/PriorSUR.csv` | 140 | `a26689c853a180c5b3690ba0e031c7dbf86dc02bd26745fe72088716b9401ee4` |
| `data/test/QS1.csv` | 206 | `2fe32e4bc725ffaf2a935f44b547354c42b13c881b75edca4f1632d8e3a73aae` |
| `data/test/QS2.csv` | 181 | `72ddf5e6c6a8fbdeb86c54308f5489899a0be556dc5b10661359a6d1f707de6a` |
| `data/test/VS.csv` | 409 | `277ca1169a78fb0a66f811caecb6743ab62c5ac694238e12202314128fffaac5` |

Total raw bytes: 1,161,750. Neither report artifact contains patient IDs (verified by substring scan over train/test IDs: 0 hits).

## 6. Implementation and tests

Created minimal project:

- `pyproject.toml` — setuptools package config, pinned dependencies, CLI entry point `novartis-pfs`, pytest config.
- `src/novartis_pfs/__init__.py`, `__main__.py`, `cli.py`, `config.py`.
- `src/novartis_pfs/data/loader.py` — exact-string CSV loader; preserves leading zeros, blank tokens, row order and row count; no imputation/deduplication.
- `src/novartis_pfs/data/schema.py` — documented table headers/day/key specs and configurable expectations.
- `src/novartis_pfs/data/inventory.py` — presence/readability, header/schema, ID uniqueness/nonempty, split membership, Day-99 boundary, target presence/validity, submission schema/finite numeric, aggregate summaries, hashes and patient-ID-free error reporting.
- `tests/conftest.py` and `tests/test_inventory.py` — 17 tests using synthetic fixtures and a real local CSV inventory smoke test.
- `.gitignore` — `.venv/`, caches, secrets, local experiments/artifacts/submissions and derived patient-level outputs, while keeping tracked `data/` untouched.
- `README.md`, `docs/STATUS.md`, `docs/DECISIONS.md` (ADR-010 added) updated; owner governance docs preserved.

Test coverage includes: valid fixture inventory; string ID/leading-zero preservation; variable test row counts and path flexibility; missing file; header mismatch; main column-count and train/test schema mismatch; duplicate/empty patient IDs; Day-99 inclusive/100 boundary, negative days, non-numeric days; target presence/absence; `PROGRESS` and `PROGRESSDAY` validity/boundary; orphan supplementary patient; optional blanks preserved; duplicate candidate visit key warns but does not deduplicate; submission header/ID mismatch/finite numeric checks; configurable patient-count expectations; CLI JSON/manifest writing and nonzero error exit; runtime limit defaults/env overrides/thread caps; real-data inventory smoke.

Final focused run: **17 passed, 0 failed, 0 skipped** (`pytest -q`, 2.92 s internal).

## 7. Limitations and handoff

- M1 covers project bootstrap, environment verification, deterministic loading, structural inventory and contract smoke checks only.
- No full missingness/event/time distribution analysis, feature support audit, feature manifest, clinical EDA, metric implementation, CV folds, baselines or models were built. Those belong to M2/M3/M4 per `docs/ROADMAP.md`.
- Local test rows are six synthetic schema placeholders (3 trial / 3 registry); they are never used for distribution estimation, model selection or performance claims.
- Duplicate candidate visit keys and blank optional day/end fields require M2 semantic review; they were intentionally not repaired.
- Hash manifest and inventory are reproducible from the exact commands in section 3.
- Checkpoint: one scoped M1 commit on `master`, pushed to existing private `origin/master`; exact SHA and push confirmation are reported in the M1 handoff. No history rewriting or force-push used.

Recommended next action: await Architect review and Owner authorization before starting M2 (Data intelligence).

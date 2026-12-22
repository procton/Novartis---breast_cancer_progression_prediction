# Novartis — Breast Cancer Progression Prediction

Local-first, **GPU-enabled for authorized Kaggle execution** research repository for the Kaggle Day-99 landmark survival ranking task. Local CPU/memory limits apply to local execution only; configurable CPU/GPU backends are maintained for future advanced architectures, while the local repository remains the single source of truth. Competition notebooks are generated only for owner-approved leaderboard campaigns.

Read AGENTS.md first. See docs/COMPETITION.md, ARCHITECTURE.md, DATA_SCHEMA.md, VALIDATION.md, ROADMAP.md, SECURITY.md, DECISIONS.md, EXPERIMENTS.md and STATUS.md.

Existing dataset root: `data/`. The 19 CSV paths are tracked in the private repository and remain unchanged. Do not redistribute competition data.

## Verified local environment (M1, 2026-12-22)

- Host: Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic x86_64; Intel Core i7-1165G7 (4 physical / 8 logical CPUs); 14 GiB visible RAM; 11 GiB swap; no NVIDIA GPU detected. CPU-first.
- System Python: `/usr/bin/python3` 3.14.4 (no global pip/pandas); `/usr/bin/python3.13` 3.13.7 selected for the isolated project environment.
- Project environment: `.venv/` (Python 3.13.7) created with `uv 0.12.5`. No global Python configuration was changed.
- Direct pinned dependencies (`pyproject.toml`): `numpy==2.5.5`, `pandas==3.1.2`; test extra: `pytest==9.2.0`.
- Runtime limits (`src/novartis_pfs/config.py`): default 4 workers, 6 computation threads, 10 GiB process-tree target; overridable with `NOVARTIS_PFS_MAX_WORKERS`, `NOVARTIS_PFS_MAX_THREADS`, `NOVARTIS_PFS_MEMORY_LIMIT_GIB`.

## Setup (tested commands)

```bash
uv venv --python /usr/bin/python3.13 .venv
uv pip install --python .venv/bin/python -e ".[test]"
```

## Usage (tested commands)

```bash
.venv/bin/novartis-pfs --version
.venv/bin/python -m pytest -q
.venv/bin/novartis-pfs inventory \
  --data-root data \
  --output reports/m1_inventory.json \
  --manifest-output reports/m1_raw_data_manifest.json
.venv/bin/novartis-pfs audit-m2 --data-root data --reports-dir reports
.venv/bin/python scripts/run_m2_audit.py
```

`inventory` validates all 19 expected CSV files, exact string IDs (16-character lowercase hex format), schema/header presence, Day-99 feature-day bounds, train target validity/finiteness (`PROGRESS` valid 0/1; `PROGRESSDAY` finite >99), cross-split ID overlap, supplemental ID membership and the numeric submission schema fixture. It reports aggregate counts only, never patient IDs, and exits non-zero on errors. Duplicate candidate visit keys are reported as warnings and preserved (not deduplicated).

`audit-m2` reproduces the M2 data-intelligence evidence (all 293 non-target column audit, missingness semantics, longitudinal availability, duplicate-key investigation, prior-treatment history, survival audit and preliminary feature-space manifest), writing only aggregate/metadata reports and never patient IDs. The six local test rows are synthetic schema fixtures excluded from distribution estimates.

## Status and next step

M1 initialization and M2 data intelligence are complete and awaiting Architect review / Owner authorization before M3. No model has been trained, no feature preprocessing fit, no Kaggle notebook has been generated, and no submission has been made. See `reports/M1_initialization.md`, `reports/M2_data_intelligence.md` and `docs/STATUS.md`.

## Roles

Owner authorizes milestones and submits manually. Architect designs/reviews read-only; local OpenCode + DeepSeek developer implements and synchronizes evidence. All technical project documents are in English.

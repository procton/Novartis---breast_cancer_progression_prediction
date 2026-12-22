# Architecture decision register

| ID | Status | Decision and rationale |
|---|---|---|
| ADR-001 | Approved by owner | Local Python implementation is the single source of truth; generate Kaggle notebooks only on demand; no parallel notebook development. |
| ADR-002 | Approved by owner | Architect leads research and reviews private remote read-only; OpenCode + DeepSeek executes local work and syncs verified artifacts; Owner approves milestones and submits. |
| ADR-003 | Confirmed competition contract | Equal-weight within-study Harrell C-index, reference lifelines, higher predicted value indicates earlier progression. Local registry evidence is not combined metric. |
| ADR-004 | Confirmed competition contract | Day-99 landmark risk set and no post-Day-99 features; censoring-aware learning. |
| ADR-005 | Proposed, pending experiments | Compact shared vs extended registry feature sets; compare with universal model, structural masking robustness and explicit trial-validation gap. |
| ADR-006 | Initial policy | CPU-first resource budgets (4 workers, 6 total computation threads, ~10 GiB process-tree target), configurable and tested; actual dependency/Python details confirmed in M1. |
| ADR-007 | Approved by owner (as reported) | Existing private repository authorized; raw data stays unchanged; additional access/transfer scope must not be inferred. |
| ADR-008 | Proposed | Repeated patient-level outer CV and separate confirmation protocol; freeze after M2/M3 feasibility audit. |
| ADR-009 | Required | Robust model promotion, atomic rollback, 3-failure escalation, no premature Kaggle submission. |
| ADR-010 | Implemented in M1 | Python 3.13.7 isolated `.venv` created with `uv 0.12.5`; direct dependencies pinned `numpy==2.5.5`, `pandas==3.1.2`, test `pytest==9.2.0`; `lifelines` deferred to M3 pending compatibility verification. CSV loading preserves exact string tokens (`dtype=str`, `keep_default_na=False`), leading zeros and blanks with no deduplication/imputation. Default resource limits 4 workers / 6 threads / 10 GiB, configurable via `NOVARTIS_PFS_*` environment variables. |

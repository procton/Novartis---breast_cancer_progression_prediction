# Project status — M1 complete, awaiting review

As of 2026-12-22. M0 closed with owner-supplied governance documentation and a private repository containing 19 tracked competition CSV paths.

M1 (Local project initialization) executed on branch `master` from commit `d867dd14880849f6395d9b1dd07c65c138f1abc4`:

- Isolated Python 3.13.7 `.venv` created with `uv 0.12.5`; pinned `numpy==2.5.5`, `pandas==3.1.2`, `pytest==9.2.0` (`pyproject.toml`). No global Python changes. `lifelines` deferred to M3.
- Minimal package `src/novartis_pfs` with deterministic exact-string CSV loader (`dtype=str`, `keep_default_na=False`), aggregate inventory/validator CLI `novartis-pfs inventory`, configurable CPU-first runtime limits, and 17 focused tests covering synthetic fixtures plus a real-data inventory smoke test.
- All 19 raw files present and unchanged: pre/post SHA-256 and size manifest matches; see `reports/m1_raw_data_manifest.json`.
- Actual local inventory: train 1,146 patients / 295 columns (`STUDYTYPE=2` only; events 606, censored 540; `PROGRESSDAY` range 100–2515); local test fixture 6 patients / 293 columns (`STUDYTYPE` 3 trial / 3 registry; synthetic placeholders); 8 supplementary headers exact in each split; zero orphan rows, zero feature days >99, zero invalid target values, submission schema valid (6 IDs match test, finite predictions).
- Non-blocking anomalies: 5 train duplicate-candidate-visit-key warnings (ECG 13, ECOG 1, PriorMED 2, PriorRAD 83, PriorSUR 8 extra rows), preserved without deduplication for M2 semantic review.
- Tests: `17 passed, 0 failed, 0 skipped` (`pytest -q`). Inventory CLI: `19/19` files, `0` errors, `5` warnings.
- Evidence: `reports/M1_initialization.md`, `reports/m1_inventory.json`, `reports/m1_raw_data_manifest.json`.
- Checkpoint: single scoped M1 commit on `master` pushed to `origin/master`; exact commit SHA and push confirmation are in the M1 handoff.

No model has been trained, no metric/CV implemented, no notebook generated, and no Kaggle submission made. Current candidate: none. Local registry CV and Kaggle scores: unavailable.

Next: await Architect review and Owner authorization before starting M2 (data intelligence). No autonomous advance.
